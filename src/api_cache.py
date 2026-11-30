"""
Shared helper for every API call in the project.

- Every response is saved to data/cache/<service>/<hash>.json together with the
  time it was received.
- Saved responses are reused instead of calling the API again.
- Calls to the same service are spaced at least MIN_INTERVAL seconds apart.
- If a live call fails and a cached copy exists, the cached copy is returned and
  marked as stale so the caller can label it with its age.
"""
import hashlib
import json
import time
from pathlib import Path

import requests

CACHE_ROOT = Path("data/cache")
MIN_INTERVAL = 1.1          # seconds between calls to the same service
_last_call = {}             # service -> time of last request


class ApiResult:
    """What every cached_get call returns."""

    def __init__(self, data, received_at, source, error=None):
        self.data = data                  # parsed JSON
        self.received_at = received_at    # unix time the response was received
        self.source = source              # "live", "cache" or "stale-cache"
        self.error = error                # error text if the live call failed

    @property
    def age_seconds(self):
        return time.time() - self.received_at

    def age_text(self):
        s = self.age_seconds
        if s < 60:
            return f"{s:.0f} s"
        if s < 3600:
            return f"{s / 60:.0f} min"
        if s < 86400:
            return f"{s / 3600:.1f} h"
        return f"{s / 86400:.1f} days"


def _cache_path(service, url, params):
    key = url + "?" + json.dumps(params or {}, sort_keys=True)
    digest = hashlib.sha256(key.encode()).hexdigest()[:24]
    return CACHE_ROOT / service / f"{digest}.json"


def _throttle(service):
    wait = MIN_INTERVAL - (time.time() - _last_call.get(service, 0))
    if wait > 0:
        time.sleep(wait)
    _last_call[service] = time.time()


def cached_get(service, url, params=None, headers=None, live=False,
               retries=3, timeout=30, validate=None, method="GET", data=None):
    """
    service : short name used for the cache folder and throttling ("xotelo", "overpass", ...)
    live    : False -> use the cache if present, call the API only on a cache miss
              True  -> always call the API (used for the "live" demo run);
                       fall back to the cache if the call fails
    validate: optional function(json) -> error string or None; a response that
              fails validation is treated as a failed call and never cached
    method/data: use method="POST" with data=... for APIs that take a request body
              (the body is included in the cache key)
    """
    cache_key_params = dict(params or {})
    if data is not None:
        cache_key_params["__body__"] = data
    path = _cache_path(service, url, cache_key_params)
    cached = None
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        cached = ApiResult(payload["data"], payload["received_at"], "cache")
        if not live:
            return cached

    last_error = None
    for attempt in range(1, retries + 1):
        _throttle(service)
        try:
            if method == "POST":
                resp = requests.post(url, params=params, headers=headers, data=data, timeout=timeout)
            else:
                resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {resp.status_code}"
                time.sleep(3 * attempt)
                continue
            resp.raise_for_status()
            body = resp.json()
            problem = validate(body) if validate else None
            if problem:
                last_error = problem
                time.sleep(2 * attempt)
                continue
            received_at = time.time()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"received_at": received_at, "url": url,
                                        "params": cache_key_params, "data": body}),
                            encoding="utf-8")
            return ApiResult(body, received_at, "live")
        except (requests.RequestException, ValueError) as e:
            last_error = str(e)
            time.sleep(2 * attempt)

    if cached is not None:
        cached.source = "stale-cache"
        cached.error = last_error
        return cached
    raise RuntimeError(f"{service} unavailable and nothing cached for this request: {last_error}")
