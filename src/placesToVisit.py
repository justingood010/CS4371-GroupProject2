"""
Task 8: places to visit and best neighbourhoods for a chosen month.

Inputs
  - OpenStreetMap attractions via the Overpass API (cached)
  - Task 1 table (neighbourhood_month.parquet) for reported incidents in the month
  - Task 4 hotels (outputs/t4_hotels.csv) for hotels nearby and prices
  - community-area boundaries (data/raw/community_areas.geojson) for the ray-casting test

Run:     python src/placesToVisit.py --months July December --budget 200
Outputs: outputs/t8_attractions_<month>.csv, outputs/t8_neighbourhoods_<month>.csv,
         outputs/t8_summary_<month>.md

------------------------------------------------------------------------------------------
Attraction scoring rule (0 to 1, higher is better)
  score = 0.5 * has_wikipedia + 0.25 * hotel_score + 0.25 * incident_score
    has_wikipedia  1 if the OSM entry has a wikipedia or wikidata tag, else 0
    hotel_score    hotels within 1 km, capped at 10, divided by 10
    incident_score 1 - (percentile rank of the area's average reported incidents that month)
  Why: OSM lists hundreds of small neighbourhood parks, and a Wikipedia article is the best
  signal we have that a place is notable to visitors, so it gets half the weight. Being near
  hotels makes a place easy to reach from where the traveler stays. Reported incidents get a
  smaller weight because they are not the same as risk to a visitor, and the busiest visitor
  areas have more reports simply because more people are there.

Neighbourhood scoring rule (0 to 1, higher is better), over the 77 community areas
  score = 0.4 * attraction_score + 0.3 * hotel_score + 0.3 * incident_score
    attraction_score  attractions in the area / most attractions in any area
    hotel_score       Task 4 hotels within budget in the area / most in any area
    incident_score    (most incidents - area's incidents) / (most - fewest), for the month
  Only areas with at least one hotel within budget can be recommended (you need somewhere to stay).
  Why: the question is where to stay or explore, so things to do and affordable hotels come
  first; incidents are included with the same weight as hotels, not more, for the reasons above.
------------------------------------------------------------------------------------------
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from api_cache import cached_get                                    # noqa: E402
from geo_utils import Neighbourhoods, haversine_km                  # noqa: E402
from incident_data import MONTHS, area_month_average, load_neighbourhood_month, month_number  # noqa: E402
from llm_utils import grounded_summary                              # noqa: E402

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "SafeStay-CS4371-student-project (course assignment; contact via UT Dallas)"
# Chicago bounding box: south, west, north, east
BBOX = (41.6445, -87.9401, 42.0230, -87.5240)
TOURISM_TYPES = ["museum", "gallery", "viewpoint", "zoo", "aquarium", "theme_park", "attraction"]
HOTEL_RADIUS_KM = 1.0
OUT_DIR = Path("outputs")
OSM_CREDIT = "Map data © OpenStreetMap contributors (ODbL)."


# --------------------------------------------------------------------------
# 1. Attractions from OpenStreetMap
# --------------------------------------------------------------------------
def overpass_query():
    s, w, n, e = BBOX
    box = f"({s},{w},{n},{e})"
    tourism = "|".join(TOURISM_TYPES)
    return (f'[out:json][timeout:120];\n(\n'
            f'  nwr["tourism"~"^({tourism})$"]["name"]{box};\n'
            f'  nwr["leisure"="park"]["name"]{box};\n'
            f');\nout center tags;')


def fetch_attractions(hoods, live=False):
    res = cached_get("overpass", OVERPASS_URL, params={"data": overpass_query()},
                     headers={"User-Agent": USER_AGENT}, live=live, timeout=180,
                     validate=lambda b: None if "elements" in b else "no elements in Overpass response")
    rows, outside = [], 0
    for el in res.data["elements"]:
        tags = el.get("tags", {})
        name = tags.get("name")
        lat = el.get("lat", (el.get("center") or {}).get("lat"))
        lon = el.get("lon", (el.get("center") or {}).get("lon"))
        if not name or lat is None or lon is None:
            continue
        area_num, area_name = hoods.locate(lat, lon)
        if area_num is None:
            outside += 1
            continue
        kind = tags.get("tourism") if tags.get("tourism") in TOURISM_TYPES else "park"
        rows.append({
            "name": name, "type": kind, "latitude": lat, "longitude": lon,
            "community_area": area_num, "neighbourhood": area_name,
            "has_wikipedia": bool(tags.get("wikipedia") or tags.get("wikidata")),
            "osm_id": f"{el['type']}/{el['id']}",
        })
    df = pd.DataFrame(rows)
    # The same place can appear as a node and as a way: keep one per name, preferring the one with Wikipedia
    df["_key"] = df["name"].str.lower().str.strip()
    df = (df.sort_values(["has_wikipedia"], ascending=False)
            .drop_duplicates("_key").drop(columns="_key").reset_index(drop=True))
    print(f"Attractions inside Chicago: {len(df)} (skipped {outside} outside the city; "
          f"{df['has_wikipedia'].sum()} with a Wikipedia article); Overpass data from {res.source}, "
          f"received {res.age_text()} ago")
    return df, res


# --------------------------------------------------------------------------
# 2. Context for each attraction
# --------------------------------------------------------------------------
def add_context(attr, hotels, area_avg):
    attr = attr.merge(area_avg[["community_area", "avg_incidents_month"]], on="community_area", how="left")
    attr["avg_incidents_month"] = attr["avg_incidents_month"].fillna(0).round(1)

    priced = hotels.dropna(subset=["cheapest_nightly"])
    counts, cheapest_names, cheapest_prices = [], [], []
    for a in attr.itertuples():
        d = [haversine_km(a.latitude, a.longitude, h.latitude, h.longitude) for h in hotels.itertuples()]
        near = hotels.assign(_d=d)
        near = near[near["_d"] <= HOTEL_RADIUS_KM]
        counts.append(len(near))
        near_priced = near[near["hotel_key"].isin(priced["hotel_key"])]
        if len(near_priced):
            best = near_priced.sort_values("cheapest_nightly").iloc[0]
            cheapest_names.append(best["hotel"])
            cheapest_prices.append(round(float(best["cheapest_nightly"]), 2))
        else:
            cheapest_names.append(None)
            cheapest_prices.append(None)
    attr["hotels_within_1km"] = counts
    attr["cheapest_hotel_within_1km"] = cheapest_names
    attr["cheapest_nightly_within_1km"] = cheapest_prices
    return attr


def rank_attractions(attr):
    a = attr.copy()
    a["hotel_score"] = a["hotels_within_1km"].clip(upper=10) / 10
    a["incident_score"] = 1 - a["avg_incidents_month"].rank(pct=True)
    a["score"] = (0.5 * a["has_wikipedia"].astype(int) + 0.25 * a["hotel_score"]
                  + 0.25 * a["incident_score"]).round(3)
    a = a.sort_values(["score", "hotels_within_1km", "name"], ascending=[False, False, True]).reset_index(drop=True)
    a.insert(0, "rank", range(1, len(a) + 1))
    return a


# --------------------------------------------------------------------------
# 3. Best neighbourhoods
# --------------------------------------------------------------------------
def rank_neighbourhoods(hoods, attr, hotels, area_avg, budget):
    base = pd.DataFrame([{"community_area": a["number"], "neighbourhood": a["name"]} for a in hoods.areas])
    n_attr = attr.groupby("community_area").size().rename("attractions")
    in_budget = hotels[hotels["cheapest_nightly"] <= budget]
    n_hot = in_budget.groupby("community_area").size().rename("hotels_in_budget")
    med = in_budget.groupby("community_area")["cheapest_nightly"].median().round(2).rename("median_nightly_price")

    nb = (base.merge(n_attr, on="community_area", how="left")
              .merge(n_hot, on="community_area", how="left")
              .merge(med, on="community_area", how="left")
              .merge(area_avg[["community_area", "avg_incidents_month"]], on="community_area", how="left"))
    nb[["attractions", "hotels_in_budget"]] = nb[["attractions", "hotels_in_budget"]].fillna(0).astype(int)
    nb["avg_incidents_month"] = nb["avg_incidents_month"].fillna(0).round(1)

    def norm_max(s):
        return s / s.max() if s.max() else s * 0

    inc = nb["avg_incidents_month"]
    nb["attraction_score"] = norm_max(nb["attractions"])
    nb["hotel_score"] = norm_max(nb["hotels_in_budget"])
    nb["incident_score"] = (inc.max() - inc) / (inc.max() - inc.min()) if inc.max() > inc.min() else 1.0
    nb["score"] = (0.4 * nb["attraction_score"] + 0.3 * nb["hotel_score"] + 0.3 * nb["incident_score"]).round(3)
    nb["eligible"] = nb["hotels_in_budget"] > 0
    nb = nb.sort_values(["eligible", "score"], ascending=[False, False]).reset_index(drop=True)
    nb["rank"] = [i + 1 if e else None for i, e in enumerate(nb["eligible"])]
    nb["recommended"] = nb["rank"].le(5).fillna(False)
    cols = ["rank", "neighbourhood", "community_area", "attractions", "avg_incidents_month",
            "hotels_in_budget", "median_nightly_price", "attraction_score", "hotel_score",
            "incident_score", "score", "eligible", "recommended"]
    return nb[cols]


# --------------------------------------------------------------------------
# 4. Grounded LLM summary
# --------------------------------------------------------------------------
def summary_payload(month, budget, top10, top5):
    return {
        "month": month,
        "incident_years": "2022-2024",
        "budget_per_night_usd": budget,
        "hotel_radius_km": HOTEL_RADIUS_KM,
        "top_10_places": [{
            "rank": int(r["rank"]), "name": r["name"], "type": r["type"],
            "neighbourhood": r["neighbourhood"], "has_wikipedia_article": bool(r["has_wikipedia"]),
            "neighbourhood_avg_reported_incidents_in_month": float(r["avg_incidents_month"]),
            "hotels_within_1km": int(r["hotels_within_1km"]),
            "cheapest_hotel_within_1km": r["cheapest_hotel_within_1km"],
            "cheapest_nightly_price_usd": r["cheapest_nightly_within_1km"],
        } for _, r in top10.iterrows()],
        "top_5_neighbourhoods": [{
            "rank": int(r["rank"]), "neighbourhood": r["neighbourhood"],
            "attractions": int(r["attractions"]),
            "avg_reported_incidents_in_month": float(r["avg_incidents_month"]),
            "hotels_within_budget": int(r["hotels_in_budget"]),
            "median_nightly_price_usd": None if pd.isna(r["median_nightly_price"]) else float(r["median_nightly_price"]),
        } for _, r in top5.iterrows()],
    }


def markdown_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Main entry point (importable by the Task 5 assistant and the map page)
# --------------------------------------------------------------------------
def build_task8(month, budget, hotels_csv=OUT_DIR / "t4_hotels.csv",
                geojson="data/raw/community_areas.geojson", live=False, with_summary=True):
    month = MONTHS[month_number(month) - 1]
    hoods = Neighbourhoods(geojson)
    if not Path(hotels_csv).exists():
        raise FileNotFoundError(f"{hotels_csv} not found; run src/hotelSearch.py (Task 4) first.")
    hotels = pd.read_csv(hotels_csv)
    area_avg = area_month_average(load_neighbourhood_month(), month)

    attr, osm = fetch_attractions(hoods, live=live)
    attr = rank_attractions(add_context(attr, hotels, area_avg))
    nb = rank_neighbourhoods(hoods, attr, hotels, area_avg, budget)
    top10 = attr.head(10)
    top5 = nb[nb["recommended"]]

    result = {"month": month, "budget": budget, "attractions": attr, "neighbourhoods": nb,
              "top10": top10, "top5": top5, "summary": None, "check_log": [],
              "osm_retrieved": osm.age_text(),
              "hotel_prices_retrieved": hotels["retrieved_at"].dropna().min() if "retrieved_at" in hotels else None}
    if with_summary:
        payload = summary_payload(month, budget, top10, top5)
        task = (f"A traveler is visiting Chicago in {month} with a budget of ${budget:g} per night. "
                "Write a short, friendly summary of the best places to visit and the best neighbourhoods "
                "to stay in or explore, using the ranked data below. Mention a few places and all five "
                "neighbourhoods with their numbers. Describe neighbourhoods by what there is to do, "
                "not by who lives there.")
        result["summary"], result["check_log"] = grounded_summary(task, payload, live=live)
    return result


def write_outputs(r):
    m = r["month"].lower()
    OUT_DIR.mkdir(exist_ok=True)
    r["attractions"].to_csv(OUT_DIR / f"t8_attractions_{m}.csv", index=False)
    r["neighbourhoods"].to_csv(OUT_DIR / f"t8_neighbourhoods_{m}.csv", index=False)

    sources = (f"\n\n---\n*Sources: attractions from OpenStreetMap via Overpass (retrieved {r['osm_retrieved']} ago); "
               f"reported incidents from the City of Chicago crimes dataset, {r['month']} averages for 2022-2024 "
               f"(Task 1); hotel prices from Xotelo, retrieved {r['hotel_prices_retrieved']} (Task 4). "
               f"{OSM_CREDIT} Reported incidents are not the same as risk to a visitor.*\n")
    top10_cols = ["rank", "name", "type", "neighbourhood", "has_wikipedia", "avg_incidents_month",
                  "hotels_within_1km", "cheapest_hotel_within_1km", "cheapest_nightly_within_1km", "score"]
    top5_cols = ["rank", "neighbourhood", "attractions", "avg_incidents_month", "hotels_in_budget",
                 "median_nightly_price", "score"]
    tables = (f"\n\n## Top 10 places to visit in {r['month']}\n\n{markdown_table(r['top10'][top10_cols])}"
              f"\n\n## Top 5 neighbourhoods (budget ${r['budget']:g}/night)\n\n{markdown_table(r['top5'][top5_cols])}")
    if r["summary"]:
        body = f"# Places to visit in Chicago in {r['month']}\n\n{r['summary']}{tables}"
    else:
        body = (f"# Places to visit in Chicago in {r['month']}\n\n"
                f"*The LLM summary did not pass the number check (or the LLM was unavailable), "
                f"so only the tables are shown.*{tables}")
    body += f"\n\nNumber check: {'; '.join(r['check_log']) or 'not run'}" + sources
    (OUT_DIR / f"t8_summary_{m}.md").write_text(body, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Task 8: places to visit and best neighbourhoods")
    p.add_argument("--months", nargs="+", default=["July", "December"])
    p.add_argument("--budget", type=float, default=200)
    p.add_argument("--live", action="store_true", help="re-query Overpass and the LLM even if cached")
    p.add_argument("--no-summary", action="store_true", help="skip the LLM summary")
    args = p.parse_args()

    for month in args.months:
        print(f"\n===== {month} =====")
        r = build_task8(month, args.budget, live=args.live, with_summary=not args.no_summary)
        write_outputs(r)
        print(r["top10"][["rank", "name", "type", "neighbourhood", "has_wikipedia", "score"]].to_string(index=False))
        print(r["top5"][["rank", "neighbourhood", "attractions", "avg_incidents_month",
                         "hotels_in_budget", "median_nightly_price", "score"]].to_string(index=False))
        print("Number check:", "; ".join(r["check_log"]) or "not run")
        print(f"Saved outputs/t8_attractions_{r['month'].lower()}.csv, t8_neighbourhoods_..., t8_summary_...")


if __name__ == "__main__":
    main()
