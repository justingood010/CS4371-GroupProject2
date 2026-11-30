"""
Shared LLM helpers (used by Task 8; reusable for Tasks 2, 5).

call_groq      one HTTPS request to Groq's chat endpoint, temperature 0, cached on disk
number_check   every number in the LLM's text must appear in the data we sent
grounded_summary  ask for a summary, check it, retry with feedback, else return None
"""
import json
import os
import re

from dotenv import load_dotenv

from api_cache import cached_get

load_dotenv()
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"

NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def call_groq(system, user, model=GROQ_MODEL, live=False):
    """Returns (reply_text, ApiResult). The API key is read from GROQ_API_KEY and never cached."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set (put it in your .env file).")
    body = {"model": model, "temperature": 0,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    res = cached_get(
        "groq", GROQ_URL, method="POST", data=json.dumps(body, sort_keys=True),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        live=live, timeout=120,
        validate=lambda b: None if b.get("choices") else f"Groq error: {b.get('error')}")
    return res.data["choices"][0]["message"]["content"], res


def _numbers_in(value, found):
    """Collect every number in a nested JSON-like value, including digits inside strings."""
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        found.add(round(float(value), 6))
    elif isinstance(value, str):
        for tok in NUMBER_RE.findall(value):
            found.add(round(float(tok.replace(",", "")), 6))
    elif isinstance(value, dict):
        for v in value.values():
            _numbers_in(v, found)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _numbers_in(v, found)


def number_check(text, payload):
    """Returns the list of numbers in text that do not appear in payload (empty list = pass)."""
    allowed = set()
    _numbers_in(payload, allowed)
    bad = []
    for tok in NUMBER_RE.findall(text):
        if round(float(tok.replace(",", "")), 6) not in allowed:
            bad.append(tok)
    return bad


SYSTEM_RULES = (
    "You write short, traveler-friendly summaries for a trip-planning app. Rules: "
    "1) Use ONLY the data in the user message. Every number you write must appear exactly as it "
    "appears in the data; do not round, add, average or compute new numbers, and do not write "
    "numbers that are not in the data (write words like 'two' instead of digits if you must count). "
    "2) Say 'reported incidents', never 'crime', 'safe', 'unsafe', 'dangerous' or 'safest'. "
    "Reported incidents are not the same as risk to a visitor, and many more people visit busy "
    "areas. Do not describe the people who live in an area. "
    "3) Do not invent places, prices or facts. 4) Plain text or simple markdown, under 250 words."
)


def grounded_summary(task_text, payload, max_attempts=3, live=False):
    """
    Ask the LLM to summarise payload and run the number check.
    Returns (summary or None, list of attempt logs).
    """
    data_text = json.dumps(payload, indent=1)
    user = f"{task_text}\n\nDATA (JSON):\n{data_text}"
    log = []
    for attempt in range(1, max_attempts + 1):
        try:
            text, _ = call_groq(SYSTEM_RULES, user, live=live)
        except RuntimeError as e:
            log.append(f"attempt {attempt}: LLM unavailable: {e}")
            return None, log
        bad = number_check(text, payload)
        log.append(f"attempt {attempt}: {'passed' if not bad else 'failed, numbers not in data: ' + ', '.join(bad)}")
        if not bad:
            return text, log
        # Retry with feedback (this also changes the request, so it is not served from cache)
        user = (f"{task_text}\n\nDATA (JSON):\n{data_text}\n\n"
                f"Your previous answer used numbers that are not in the data: {', '.join(bad)}. "
                "Rewrite it using only numbers copied exactly from the data.")
    return None, log
