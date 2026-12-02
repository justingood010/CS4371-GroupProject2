"""
Task 3. Crime Levels from LLMs, Checked Against the Data

Ask two LLMs (Groq gpt-oss-120b and Gemini Flash) to rate Chicago's 77 community areas
for reported incidents, without and with the Task 1 data, and compare with the real figures.

All LLM numbers are LLM estimates. Every API call is cached (api_cache), temperature is 0, keys come from .env.

Outputs: outputs/t3_llm_answers.json, outputs/t3_comparison.csv, outputs/t3_metrics.txt

Run from the repo folder after Task 1:  python3 src/llmRatings.py   (add --live to ask again)

"""

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from api_cache import cached_get                    
from incident_data import load_neighbourhood_month  
from llm_utils import GROQ_MODEL, GROQ_URL        

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
OUT = Path("outputs")

AREA_NAMES = {
    1: "Rogers Park", 2: "West Ridge", 3: "Uptown", 4: "Lincoln Square", 5: "North Center",
    6: "Lake View", 7: "Lincoln Park", 8: "Near North Side", 9: "Edison Park", 10: "Norwood Park",
    11: "Jefferson Park", 12: "Forest Glen", 13: "North Park", 14: "Albany Park",
    15: "Portage Park", 16: "Irving Park", 17: "Dunning", 18: "Montclare", 19: "Belmont Cragin",
    20: "Hermosa", 21: "Avondale", 22: "Logan Square", 23: "Humboldt Park", 24: "West Town",
    25: "Austin", 26: "West Garfield Park", 27: "East Garfield Park", 28: "Near West Side",
    29: "North Lawndale", 30: "South Lawndale", 31: "Lower West Side", 32: "Loop",
    33: "Near South Side", 34: "Armour Square", 35: "Douglas", 36: "Oakland", 37: "Fuller Park",
    38: "Grand Boulevard", 39: "Kenwood", 40: "Washington Park", 41: "Hyde Park", 42: "Woodlawn",
    43: "South Shore", 44: "Chatham", 45: "Avalon Park", 46: "South Chicago", 47: "Burnside",
    48: "Calumet Heights", 49: "Roseland", 50: "Pullman", 51: "South Deering", 52: "East Side",
    53: "West Pullman", 54: "Riverdale", 55: "Hegewisch", 56: "Garfield Ridge",
    57: "Archer Heights", 58: "Brighton Park", 59: "McKinley Park", 60: "Bridgeport",
    61: "New City", 62: "West Elsdon", 63: "Gage Park", 64: "Clearing", 65: "West Lawn",
    66: "Chicago Lawn", 67: "West Englewood", 68: "Englewood", 69: "Greater Grand Crossing",
    70: "Ashburn", 71: "Auburn Gresham", 72: "Beverly", 73: "Washington Heights",
    74: "Mount Greenwood", 75: "Morgan Park", 76: "O'Hare", 77: "Edgewater",
}
NAME_TO_AREA = {re.sub(r"[^a-z0-9]", "", n.lower()): a for a, n in AREA_NAMES.items()}

SYSTEM = ("You help a university project compare what language models say about reported incidents "
          "in Chicago with official police data. Answer with JSON only. Say 'reported incidents'.")
SHAPE = ('Return JSON with one entry for every area in the list and no others: {"ratings": [{"name": '
         '"<name exactly as in the list>", "rating": <whole number 1-5>, "incidents_per_month": '
         '<number>}, ...]}. rating: 1 = fewest reported incidents, 5 = most, compared with the other '
         'areas. incidents_per_month: your estimate of police-reported incidents per month in 2022-2024.')


def real_monthly_average():
    # Average reported incidents per month per area. A month with no row counts as 0.
    df = load_neighbourhood_month()                  # Drops area 0.
    n_months = df[["year", "month"]].drop_duplicates().shape[0]
    totals = df.groupby("community_area")["total_incidents"].sum()
    return {a: round(float(totals.get(a, 0)) / n_months, 1) for a in AREA_NAMES}, n_months


def build_prompt(real, n_months, with_data):
    if not with_data:
        areas = "\n".join(AREA_NAMES.values())
        return (f"Chicago's 77 community areas:\n{areas}\n\nUsing only what you already know, "
                f"rate each area and estimate its reported incidents per month.\n{SHAPE}")
    csv = "name,avg_incidents_per_month\n" + "\n".join(
        f'"{AREA_NAMES[a]}",{v}' for a, v in real.items())
    return (f"Average police-reported incidents per month in Chicago's 77 community areas, from "
            f"{n_months} months of City of Chicago data (2022-2024), as CSV:\n{csv}\n\n"
            f"Using this data, rate each area and estimate its reported incidents per month.\n{SHAPE}")


def call_gemini(system, user, live=False):
    # Gemini over plain HTTPS, temperature 0, cached.
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set (put it in your .env file).")
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    res = cached_get("gemini", GEMINI_URL.format(os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")),
                     method="POST", data=json.dumps(body, sort_keys=True), live=live, timeout=180,
                     headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                     validate=lambda b: None if b.get("candidates") else f"Gemini error: {b.get('error')}")
    parts = res.data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts if not p.get("thought")), res


def call_groq_long(system, user, live=False):
    # Like the team's call_groq, but allows a longer reply. A list of 77 areas
    # needs more room than Groq's default, which cut the answer off. Cached, temperature 0.
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set (put it in your .env file).")
    body = {"model": GROQ_MODEL, "temperature": 0, "max_completion_tokens": 16000,
            "reasoning_effort": "low", "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    res = cached_get("groq", GROQ_URL, method="POST", data=json.dumps(body, sort_keys=True),
                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                     live=live, timeout=180,
                     validate=lambda b: None if b.get("choices") else f"Groq error: {b.get('error')}")
    return res.data["choices"][0]["message"].get("content") or "", res


def validate(text):
    # Returns (valid {area: (rating, estimate)}, problems, invented names).
    m = re.search(r"\{.*\}", text, re.S) # Grabs the JSON even if the model wraps it in extra text.
    try:
        ratings = json.loads(m.group(0))["ratings"] if m else None
    except (json.JSONDecodeError, KeyError, TypeError):
        ratings = None
    if not isinstance(ratings, list):
        return {}, ['reply is not JSON with a "ratings" list'], []
    valid, problems, invented = {}, [], []
    for e in ratings:
        e = e if isinstance(e, dict) else {}
        name, rating, est = str(e.get("name", "")), e.get("rating"), e.get("incidents_per_month")
        area = NAME_TO_AREA.get(re.sub(r"[^a-z0-9]", "", name.lower()))
        if area is None:
            invented.append(name)
        elif not (type(rating) in (int, float) and rating == int(rating) and 1 <= rating <= 5):
            problems.append(f"{name}: rating {rating!r} is not a whole number from 1 to 5")
        elif not (type(est) in (int, float) and est >= 0):
            problems.append(f"{name}: incidents_per_month {est!r} is not a number >= 0")
        else:
            valid.setdefault(area, (int(rating), float(est)))
    return valid, problems, invented


def ask(call, user, live):
    # Ask, validate, and retry up to 3 times with the problems listed.
    prompt, log, rec = user, [], {"valid": {}, "problems": ["no answer"], "invented": []}
    for attempt in range(1, 4):
        try:
            text, res = call(SYSTEM, prompt, live=live)
        except RuntimeError as e:
            log.append(f"attempt {attempt}: model unavailable: {e}")
            break
        valid, problems, invented = validate(text)
        log.append(f"attempt {attempt} ({res.source}): {'; '.join(problems[:5]) or 'passed'}")
        rec = {"raw_reply": text, "received_at": res.received_at, "valid": valid,
               "problems": problems, "invented": invented}
        if not problems:
            break
        prompt = (f"{user}\n\nAttempt {attempt + 1}. Your previous answer had these problems: "
                  f"{'; '.join(problems[:20])}. Answer again.")
    rec["attempts"] = log
    print("  " + " | ".join(log))
    return rec


def ranks(values):
    # Rank the values from smallest (1) up. Tied values all get the average of their ranks.
    order = sorted(range(len(values)), key=lambda i: values[i])
    r, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    # Spearman correlation: rank both lists, then measure how closely the ranks line up. 
    # Returns None if there isn't enough data.
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)
    return cov / var ** 0.5 if var else None


def compare(valid, real):
    # LLM top 5 = highest rating, ties broken by the higher estimate.
    areas = sorted(valid)
    real_top5 = sorted(real, key=lambda a: -real[a])[:5]
    llm_top5 = sorted(areas, key=lambda a: (-valid[a][0], -valid[a][1]))[:5]
    errors = [abs(valid[a][1] - real[a]) / real[a] * 100 for a in areas if real[a] > 0]
    return {"answered": len(areas),
            "spearman": spearman([valid[a][0] for a in areas], [real[a] for a in areas]) if len(areas) > 2 else None,
            "real_top5": [AREA_NAMES[a] for a in real_top5],
            "llm_top5": [AREA_NAMES[a] for a in llm_top5],
            "top5_overlap": len(set(real_top5) & set(llm_top5)),
            "median_pct_error": statistics.median(errors) if errors else None,
            "skipped": [n for a, n in AREA_NAMES.items() if a not in valid]}


def main():
    p = argparse.ArgumentParser(description="Task 3: LLM ratings vs Task 1 data")
    p.add_argument("--live", action="store_true", help="ignore cached answers and ask again")
    live = p.parse_args().live

    real, n_months = real_monthly_average()
    models = {"main": f"groq/{GROQ_MODEL}", "second": f"gemini/{os.getenv('GEMINI_MODEL', 'gemini-flash-lite-latest')}"}
    calls = {"main": call_groq_long, "second": call_gemini}
    lines = [f"Task 3: LLM ratings vs average reported incidents per month ({n_months} months, 2022-2024, "
             f"areas 1-77). Temperature 0. LLM numbers are LLM estimates.",
             "LLM top 5 = highest rating, ties broken by the higher estimate. "
             "Error = |estimate - real| / real * 100.", ""]
    answers, rows = {"models": models, "runs": {}}, {a: [a, n, real[a]] for a, n in AREA_NAMES.items()}
    header = ["community_area", "name", "real_avg_per_month"]

    for with_data in (False, True):
        for who in ("main", "second"):
            run = f"{who}_{'with' if with_data else 'without'}_data"
            print(f"Asking {run} ({models[who]}) ...")
            rec = ask(calls[who], build_prompt(real, n_months, with_data), live)
            m = compare(rec["valid"], real)
            answers["runs"][run] = {"model": models[who], "with_data": with_data, **rec, "metrics": m}
            header += [f"{run}_rating", f"{run}_estimate", f"{run}_pct_error"]
            for a, row in rows.items():
                r, e = rec["valid"].get(a, ("", ""))
                row += [r, e, round(abs(e - real[a]) / real[a] * 100, 1) if e != "" and real[a] else ""]
            fmt = lambda x, d: "n/a" if x is None else f"{x:.{d}f}"   
            lines += [f"--- {run} ({models[who]}) ---",
                      f"Areas answered: {m['answered']} of 77",
                      f"Spearman (rating vs real monthly average): {fmt(m['spearman'], 3)}",
                      f"Real top 5 also in LLM top 5: {m['top5_overlap']} of 5",
                      f"  real: {', '.join(m['real_top5'])}",
                      f"  LLM:  {', '.join(m['llm_top5'])}",
                      f"Median percentage error: {fmt(m['median_pct_error'], 1)}%",
                      f"Skipped ({len(m['skipped'])}): {', '.join(m['skipped']) or 'none'}",
                      f"Invented ({len(rec['invented'])}): {', '.join(rec['invented']) or 'none'}",
                      f"Problems left after retries: {'; '.join(rec['problems'][:5]) or 'none'}", ""]

    OUT.mkdir(exist_ok=True)
    (OUT / "t3_llm_answers.json").write_text(json.dumps(answers, indent=1), encoding="utf-8")
    with open(OUT / "t3_comparison.csv", "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for row in rows.values():
            f.write(",".join(f'"{v}"' if isinstance(v, str) and v else str(v) for v in row) + "\n")
    (OUT / "t3_metrics.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines) + f"\nSaved t3_llm_answers.json, t3_comparison.csv and t3_metrics.txt in {OUT}/")


if __name__ == "__main__":
    main()
