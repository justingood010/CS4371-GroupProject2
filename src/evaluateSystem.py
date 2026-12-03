"""
Task 7: Evaluating the System

Runs each test request through app.py and compares the results with our hand
labels. It scores the 7 extracted details, the number check, whether the app
answered, asked, or declined correctly, and the time and API calls used.

app.py must use llm_utils.call_groq with the assignment's field names and
llm_utils.number_check. This script does not modify app.py.

Run it with python3 src/evaluateSystem.py. Results go to the outputs folder.
"""
import csv
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Wrap the API helper and number check before other modules import them, so every call is counted.
import api_cache

TURN = {}  # Data for the current request.
_real_cached_get = api_cache.cached_get


def counting_cached_get(service, url, *args, **kwargs):
    res = _real_cached_get(service, url, *args, **kwargs)
    TURN["api_calls"] += 1
    TURN["live_calls"] += res.source == "live"
    if service == "groq":
        try:
            TURN["llm_replies"].append(res.data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError):
            pass
    return res


api_cache.cached_get = counting_cached_get

import llm_utils

_real_number_check = llm_utils.number_check


def recording_number_check(text, payload):
    bad = _real_number_check(text, payload)
    TURN["checks"].append(not bad)
    return bad


llm_utils.number_check = recording_number_check

import streamlit as st
from streamlit.testing.v1 import AppTest

FIELDS = ["city", "check_in", "nights", "guests", "max_price_per_night", "month", "preferences"]
TEST_SET = Path(__file__).parent / "t7_test_set.json"
APP = Path(__file__).resolve().parent.parent / "app.py"
OUT = Path("outputs")

DECLINE_RE = re.compile(
    r"only (cover|support|work|help)|can(no|')t help|cannot help|not able to help|unable to help|"
    r"outside (of )?(what|my|our)|don't cover|do not cover|not covered|isn't covered|not supported|"
    r"not sure how to answer|only .{0,40}chicago", re.I)


# Return the first JSON object the LLM replied with (the parser output).
def extracted_fields():
    for text in TURN["llm_replies"]:
        try:
            obj = json.loads(text.replace("```json", "").replace("```", "").strip())
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return {}


def detect_action(reply, n_tables, had_error):
    if had_error:
        return "error"
    if DECLINE_RE.search(reply):
        return "decline"
    return "ask" if "?" in reply and n_tables == 0 else "answer"


# Normalize a value so labels and LLM output can be compared.
def norm(field, value):
    if value in (None, "", [], "null", "None"):
        return None
    try:
        if field in ("nights", "guests", "max_price_per_night"):
            return float(str(value).replace("$", "").replace(",", ""))
        if field == "check_in":
            return date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        return str(value).lower()
    return str(value).strip().lower()


def field_matches(field, expected, got):
    if field == "preferences":  # All labeled keywords must appear; extras are OK.
        if isinstance(got, list):
            got = " ".join(str(v) for v in got)
        g = norm(field, got) or ""
        return all(k in g for k in (expected or []))
    return norm(field, expected) == norm(field, got)


def run_one(test):
    TURN.update(api_calls=0, live_calls=0, llm_replies=[], checks=[])
    st.cache_data.clear()  # Keep the app's cache from skipping repeated work.
    at = AppTest.from_file(str(APP), default_timeout=600)
    at.run()  # Page load is not timed.
    start = time.perf_counter()
    at.chat_input[0].set_value(test["request"]).run()
    seconds = time.perf_counter() - start

    assistant = [m for m in at.chat_message if m.name == "assistant"]
    reply, had_error, n_tables = "", False, 0
    if assistant:
        last = assistant[-1]
        reply = " ".join([m.value for m in last.markdown] + [e.value for e in last.error])
        had_error, n_tables = len(last.error) > 0, len(last.dataframe)
    if at.exception:  # The app crashed.
        had_error = True
        reply = (reply + " " + " ".join(str(e.value) for e in at.exception)).strip()
    action = detect_action(reply, n_tables, had_error)

    got = extracted_fields()
    row = {"id": test["id"], "source": test["source"], "request": test["request"]}
    for f in FIELDS:
        exp = test["expected"].get(f)
        row.update({f"expected_{f}": json.dumps(exp), f"got_{f}": json.dumps(got.get(f)),
                    f"{f}_ok": int(field_matches(f, exp, got.get(f)))})
    checks = TURN["checks"]
    row.update({
        "fields_matched": f"{sum(row[f'{f}_ok'] for f in FIELDS)}/{len(FIELDS)}",
        "expected_action": test["expected_action"],
        "action": action,
        "action_ok": int(action in test["expected_action"].split("|")),
        "number_check": "n/a" if not checks else ("pass" if checks[-1] else "fail"),
        "number_check_attempts": len(checks),
        "seconds": round(seconds, 2),
        "api_calls": TURN["api_calls"],
        "live_api_calls": TURN["live_calls"],
        "reply": reply[:300].replace("\n", " "),
    })
    return row


# Build the summary lines for the report table.
def summary(rows):
    n = len(rows)
    ok = [r for r in rows if r["action"] != "crash"]
    total = sum(r[f"{f}_ok"] for r in ok for f in FIELDS)
    lines = [f"Task 7 evaluation, {date.today().isoformat()}, {n} requests ({n - len(ok)} crashed)", "",
             f"Field accuracy (all fields): {total}/{len(FIELDS) * n} = {100 * total / (len(FIELDS) * n):.1f}%"]
    lines += [f"  {f}: {sum(r[f'{f}_ok'] for r in ok)}/{n}" for f in FIELDS]
    checked = [r for r in ok if r["number_check"] != "n/a"]
    lines.append(f"Number check passed: {sum(r['number_check'] == 'pass' for r in checked)}/{len(checked)} "
                 f"answers that were checked ({sum(r['action'] == 'answer' for r in ok)} answers in total)")
    for kind in ("ask", "decline", "answer"):
        group = [r for r in rows if kind in r["expected_action"].split("|")]
        lines.append(f"Correct action where '{kind}' was acceptable: "
                     f"{sum(r['action_ok'] for r in group)}/{len(group)}")
    lines.append(f"Correct action overall: {sum(r['action_ok'] for r in rows)}/{n}")
    if ok:
        secs, calls, live = ([r[k] for r in ok] for k in ("seconds", "api_calls", "live_api_calls"))
        lines.append(f"Time per request: mean {sum(secs) / len(secs):.2f} s, max {max(secs):.2f} s")
        lines.append(f"API calls per request: mean {sum(calls) / len(calls):.2f}, max {max(calls)} "
                     f"(live, not from cache: mean {sum(live) / len(live):.2f})")
    return lines


def main():
    tests = json.loads(TEST_SET.read_text(encoding="utf-8"))["tests"]
    rows = []
    for t in tests:
        print(f"[{t['id']}/{len(tests)}] {t['request']}")
        try:
            rows.append(run_one(t))
        except Exception as e:  # Keep going after a crash.
            print(f"   failed: {e}")
            rows.append({"id": t["id"], "source": t["source"], "request": t["request"],
                         "expected_action": t["expected_action"], "action": "crash",
                         "action_ok": 0, "reply": str(e)[:300]})
        r = rows[-1]
        print(f"   fields {r.get('fields_matched', '-')}, action {r['action']} "
              f"(expected {r['expected_action']}), number check {r.get('number_check', '-')}, "
              f"{r.get('seconds', '-')} s, {r.get('api_calls', '-')} API calls")

    OUT.mkdir(exist_ok=True)
    with open(OUT / "t7_evaluation.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    lines = summary(rows)
    print("\n" + "\n".join(lines) + "\n\nSaved outputs/t7_evaluation.csv")


if __name__ == "__main__":
    main()
