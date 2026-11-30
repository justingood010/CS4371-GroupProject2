"""
Task 4: hotel search, prices by booking site, cheapest option and nearby alternatives.

Data: Xotelo (free, no key). /api/list gives hotels with coordinates,
/api/rates gives the nightly price per room on each booking site.

Run examples
  python src/hotelSearch.py --check-in 2027-03-12 --nights 3 --guests 2 --budget 180 --month July
  python src/hotelSearch.py --check-in 2027-03-12 --nights 3 --guests 2 --budget 180 --live --max-hotels 20

Outputs
  outputs/t4_hotels.csv   one row per hotel: coordinates, neighbourhood, price per site,
                          cheapest site, total for the stay, retrieval time
  outputs/t4_nearby.csv   hotels within 2 km of each chosen hotel, cheapest first
"""
import argparse
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from api_cache import cached_get              # noqa: E402
from geo_utils import Neighbourhoods, haversine_km  # noqa: E402

LOCATION_KEY = "g35805"   # Chicago on Xotelo
LIST_URL = "https://data.xotelo.com/api/list"
RATES_URL = "https://data.xotelo.com/api/rates"
OUT_DIR = Path("outputs")
NEARBY_RADIUS_KM = 2.0


def _xotelo_ok(body):
    """Validation for Xotelo responses: an 'error' field means the call failed."""
    if not isinstance(body, dict) or body.get("error") or "result" not in body:
        return f"Xotelo error: {body.get('error') if isinstance(body, dict) else body}"
    return None


def _fmt_time(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------------------------------
# 1. Hotels with coordinates and neighbourhood
# --------------------------------------------------------------------------
def fetch_hotels(hoods, max_hotels=60, page_size=100, max_pages=5):
    """Page through /api/list until we have max_hotels hotels located inside Chicago."""
    hotels, outside, offset = [], 0, 0
    for _ in range(max_pages):
        res = cached_get("xotelo", LIST_URL,
                         params={"location_key": LOCATION_KEY, "offset": offset,
                                 "limit": page_size, "sort": "best_value"},
                         validate=_xotelo_ok)
        page = res.data["result"]["list"]
        if not page:
            break
        for h in page:
            geo = h.get("geo") or {}
            lat, lon = geo.get("latitude"), geo.get("longitude")
            if lat is None or lon is None:
                continue
            area_num, area_name = hoods.locate(float(lat), float(lon))
            if area_num is None:
                outside += 1          # listed under Chicago but outside the city limits
                continue
            hotels.append({
                "hotel_key": h["key"],
                "hotel": h["name"],
                "type": h.get("accommodation_type"),
                "latitude": float(lat),
                "longitude": float(lon),
                "community_area": area_num,
                "neighbourhood": area_name,
                "list_retrieved_at": _fmt_time(res.received_at),
            })
            if len(hotels) >= max_hotels:
                break
        if len(hotels) >= max_hotels:
            break
        offset += page_size
        if offset >= res.data["result"].get("total_count", 0):
            break
    print(f"Hotels inside Chicago: {len(hotels)} (skipped {outside} outside the city boundary)")
    return pd.DataFrame(hotels)


# --------------------------------------------------------------------------
# 2. Prices by booking site
# --------------------------------------------------------------------------
def fetch_rates(hotels, check_in, nights, guests, rooms=1, live=False):
    """
    One /api/rates call per hotel. Returns (long table of prices, status dict).
    live=True calls the API for every hotel; if a call fails we fall back to the
    cached response for the same request and label it with its age.
    """
    check_out = check_in + timedelta(days=nights)
    rows, status = [], {"live": 0, "cache": 0, "stale-cache": 0, "unavailable": 0, "errors": []}
    for i, h in enumerate(hotels.itertuples(), 1):
        params = {"hotel_key": h.hotel_key, "chk_in": check_in.isoformat(),
                  "chk_out": check_out.isoformat(), "adults": guests, "rooms": rooms,
                  "currency": "USD"}
        try:
            res = cached_get("xotelo", RATES_URL, params=params, live=live, validate=_xotelo_ok)
        except RuntimeError as e:
            status["unavailable"] += 1
            status["errors"].append(f"{h.hotel}: {e}")
            continue
        status[res.source] += 1
        if res.error:
            status["errors"].append(f"{h.hotel}: live call failed ({res.error}); using cache")
        for r in res.data["result"].get("rates") or []:
            if r.get("rate") is None:
                continue
            rows.append({
                "hotel_key": h.hotel_key,
                "site": r.get("name") or r.get("code"),
                "nightly_price": round(float(r["rate"]), 2),
                "retrieved_at": _fmt_time(res.received_at),
                "price_source": res.source,
                "price_age": res.age_text(),
            })
        if i % 10 == 0:
            print(f"  rates: {i}/{len(hotels)} hotels done")
    return pd.DataFrame(rows), status


def status_message(status):
    """Plain-English line about where the prices came from (shown to the user)."""
    msg = (f"Prices: {status['live']} hotels live, {status['cache']} from cache, "
           f"{status['stale-cache']} from cache because the live call failed, "
           f"{status['unavailable']} unavailable.")
    if status["stale-cache"] or status["unavailable"]:
        msg += " The hotel price service did not answer for some hotels; cached prices are labelled with their age."
    return msg


# --------------------------------------------------------------------------
# 3. One row per hotel: price per site, cheapest site, total
# --------------------------------------------------------------------------
def build_hotel_table(hotels, rates, nights):
    if rates.empty:
        table = hotels.copy()
        for c in ["cheapest_site", "cheapest_nightly", "total_stay", "retrieved_at",
                  "price_source", "price_age"]:
            table[c] = None
        return table

    wide = rates.pivot_table(index="hotel_key", columns="site", values="nightly_price", aggfunc="min")
    wide.columns = [f"price_{c}" for c in wide.columns]

    cheapest = rates.loc[rates.groupby("hotel_key")["nightly_price"].idxmin(),
                         ["hotel_key", "site", "nightly_price", "retrieved_at", "price_source", "price_age"]]
    cheapest = cheapest.rename(columns={"site": "cheapest_site", "nightly_price": "cheapest_nightly"})

    table = hotels.merge(wide, left_on="hotel_key", right_index=True, how="left")
    table = table.merge(cheapest, on="hotel_key", how="left")
    # Xotelo prices are per room per night, so the stay total is nightly price x nights
    table["total_stay"] = (table["cheapest_nightly"] * nights).round(2)
    table["nights"] = nights
    return table


# --------------------------------------------------------------------------
# 4. Cheapest options
# --------------------------------------------------------------------------
def load_top5_areas(month):
    """Community areas in the Task 2 top-5 (most incidents) list for the month, or None if not available."""
    if not month:
        return None
    path = OUT_DIR / f"t2_outlook_{month.lower()}.csv"
    if not path.exists():
        print(f"NOTE: {path} not found; run Task 2 for {month} first. Skipping the 'outside top-5' option.")
        return None
    t2 = pd.read_csv(path)
    top = t2[t2["list_reason"] == "Highest Incidents"]["community_area"]
    return set(int(float(a)) for a in top)


def cheapest_options(table, budget, top5_areas=None):
    priced = table.dropna(subset=["cheapest_nightly"])
    in_budget = priced[priced["cheapest_nightly"] <= budget].sort_values("cheapest_nightly")
    result = {"in_budget_count": len(in_budget),
              "cheapest": in_budget.iloc[0] if len(in_budget) else None,
              "cheapest_outside_top5": None}
    if top5_areas is not None:
        calmer = in_budget[~in_budget["community_area"].isin(top5_areas)]
        result["cheapest_outside_top5"] = calmer.iloc[0] if len(calmer) else None
    return result


# --------------------------------------------------------------------------
# 5. Nearby alternatives (haversine, within 2 km)
# --------------------------------------------------------------------------
def nearby_hotels(table, hotel_key, radius_km=NEARBY_RADIUS_KM):
    base = table[table["hotel_key"] == hotel_key]
    if base.empty:
        raise KeyError(f"Unknown hotel_key {hotel_key}")
    base = base.iloc[0]
    others = table[table["hotel_key"] != hotel_key].copy()
    others["distance_km"] = [round(haversine_km(base.latitude, base.longitude, r.latitude, r.longitude), 2)
                             for r in others.itertuples()]
    near = others[others["distance_km"] <= radius_km]
    near = near.sort_values(["cheapest_nightly", "distance_km"], na_position="last")
    near.insert(0, "chosen_hotel", base.hotel)
    return near[["chosen_hotel", "hotel", "hotel_key", "cheapest_nightly", "cheapest_site",
                 "distance_km", "neighbourhood", "community_area", "retrieved_at", "price_source"]]


# --------------------------------------------------------------------------
# Main entry point (also importable by the Task 5 assistant and Task 8)
# --------------------------------------------------------------------------
def validate_dates(check_in, nights):
    today = date.today()
    if check_in <= today:
        raise ValueError("Check-in must be in the future: prices exist only for dates that can still be booked.")
    if check_in > today + timedelta(days=335):
        raise ValueError("Check-in must be within about 11 months from today.")
    if not 1 <= nights <= 30:
        raise ValueError("Nights must be between 1 and 30.")


def search_hotels(check_in, nights, guests, budget, month=None, max_hotels=60, live=False, rooms=1,
                  geojson="data/raw/community_areas.geojson"):
    validate_dates(check_in, nights)
    hoods = Neighbourhoods(geojson)
    hotels = fetch_hotels(hoods, max_hotels=max_hotels)
    rates, status = fetch_rates(hotels, check_in, nights, guests, rooms=rooms, live=live)
    table = build_hotel_table(hotels, rates, nights)
    options = cheapest_options(table, budget, load_top5_areas(month))
    return {"table": table, "status": status, "message": status_message(status),
            "options": options, "check_in": check_in, "nights": nights,
            "guests": guests, "budget": budget, "month": month}


def _describe(row, label):
    if row is None:
        return f"{label}: none found within budget"
    return (f"{label}: {row.hotel} ({row.neighbourhood}) ${row.cheapest_nightly:.2f}/night on "
            f"{row.cheapest_site}, ${row.total_stay:.2f} total; price retrieved {row.retrieved_at} "
            f"({row.price_source}, {row.price_age} old)")


def main():
    p = argparse.ArgumentParser(description="Task 4 hotel search")
    p.add_argument("--check-in", required=True, help="YYYY-MM-DD, in the future")
    p.add_argument("--nights", type=int, default=3)
    p.add_argument("--guests", type=int, default=2)
    p.add_argument("--rooms", type=int, default=1)
    p.add_argument("--budget", type=float, required=True, help="max price per night in USD")
    p.add_argument("--month", default=None, help="month name for the Task 2 top-5 check, e.g. July")
    p.add_argument("--max-hotels", type=int, default=60)
    p.add_argument("--live", action="store_true", help="call the API even if prices are cached")
    p.add_argument("--nearby", nargs="*", default=None,
                   help="hotel_key(s) to list nearby alternatives for (default: the two cheapest in budget)")
    args = p.parse_args()

    check_in = date.fromisoformat(args.check_in)
    res = search_hotels(check_in, args.nights, args.guests, args.budget, args.month,
                        args.max_hotels, args.live, args.rooms)
    table, opts = res["table"], res["options"]

    OUT_DIR.mkdir(exist_ok=True)
    table.to_csv(OUT_DIR / "t4_hotels.csv", index=False)
    print(f"\nSaved {len(table)} hotels to {OUT_DIR / 't4_hotels.csv'}")
    print(res["message"])
    for err in res["status"]["errors"][:5]:
        print("  ", err)

    print(f"\n{opts['in_budget_count']} hotels at or under ${args.budget:.0f}/night")
    print(_describe(opts["cheapest"], "Cheapest within budget"))
    if args.month:
        print(_describe(opts["cheapest_outside_top5"],
                        f"Cheapest within budget outside the {args.month} top-5 incident areas"))

    keys = args.nearby
    if not keys:
        in_budget = table[table["cheapest_nightly"] <= args.budget].sort_values("cheapest_nightly")
        keys = list(in_budget["hotel_key"].head(2))
    frames = []
    for k in keys:
        near = nearby_hotels(table, k)
        print(f"\n{len(near)} hotels within {NEARBY_RADIUS_KM:g} km of {near['chosen_hotel'].iloc[0] if len(near) else k}")
        frames.append(near)
    if frames:
        pd.concat(frames).to_csv(OUT_DIR / "t4_nearby.csv", index=False)
        print(f"Saved nearby alternatives for {len(keys)} hotels to {OUT_DIR / 't4_nearby.csv'}")


if __name__ == "__main__":
    main()
