"""
Download Chicago's 77 community-area boundaries (dataset igwz-8jzy) as GeoJSON.

Outputs
  data/raw/community_areas.geojson     boundaries used by the ray-casting code (Tasks 4 and 8)
  data/raw/community_area_names.csv    community_area,community_name (also useful for Task 1)

Run:  python src/CommunityAreas.py
"""
import csv
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from api_cache import cached_get          # noqa: E402
from geo_utils import Neighbourhoods      # noqa: E402

load_dotenv()
URL = "https://data.cityofchicago.org/resource/igwz-8jzy.geojson"
GEOJSON_OUT = Path("data/raw/community_areas.geojson")
NAMES_OUT = Path("data/raw/community_area_names.csv")


def main():
    token = os.getenv("CHICAGO_APP_TOKEN")
    headers = {"X-App-Token": token} if token else None
    res = cached_get("chicago_boundaries", URL, params={"$limit": 1000}, headers=headers,
                     validate=lambda b: None if b.get("features") else "no features in response")
    print(f"Boundaries from {res.source} (received {res.age_text()} ago)")

    GEOJSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    GEOJSON_OUT.write_text(json.dumps(res.data), encoding="utf-8")

    hoods = Neighbourhoods(GEOJSON_OUT)
    if len(hoods.areas) != 77:
        print(f"WARNING: expected 77 community areas, got {len(hoods.areas)}")

    with open(NAMES_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["community_area", "community_name"])
        for a in sorted(hoods.areas, key=lambda a: a["number"]):
            w.writerow([a["number"], a["name"]])
    print(f"Saved {len(hoods.areas)} areas to {GEOJSON_OUT} and {NAMES_OUT}")


if __name__ == "__main__":
    main()
