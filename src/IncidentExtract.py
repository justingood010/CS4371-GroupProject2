"""
Task 1a: Incident Data Extraction Pipeline
------------------------------------------
Downloads raw incident reports from the Chicago Open Data API (Socrata) for 
the specified date range (2022-2024). Utilizes a robust caching mechanism 
to prevent rate-limiting and avoid unnecessary API calls.

Inputs:
    - Environment variable: CHICAGO_APP_TOKEN (from .env)
    - API Endpoint: https://data.cityofchicago.org/resource/ijzp-q8t2.json

Outputs:
    - data/raw/chicago_incidents_2022_2024.parquet
    - data/cache/chicago/*.json (Cached API responses)

Sample Run:
    python src/IncidentExtract.py
"""

import os
import pandas as pd
import time
from pathlib import Path
from dotenv import load_dotenv
from api_cache import cached_get  # Import the helper

# Setup
load_dotenv()
APP_TOKEN = os.getenv("CHICAGO_APP_TOKEN")

if not APP_TOKEN:
    raise ValueError("API Token not found! Check your .env file.")

URL = "https://data.cityofchicago.org/resource/ijzp-q8t2.json"
headers = {"X-App-Token": APP_TOKEN}

DATA_RAW_DIR = Path("data/raw")
DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

start_date = "2022-01-01T00:00:00"
end_date = "2025-01-01T00:00:00"
where_clause = f"date >= '{start_date}' AND date < '{end_date}'"

# Use a limit of 20000. 
# The api_cache script will handle the 503 errors automatically by retrying
limit = 50000 
offset = 0
all_data = []

print("Starting download (using shared api_cache)...")

while True:
    params = {
        "$where": where_clause,
        "$limit": limit,
        "$offset": offset,
        "$order": "date ASC"
    }

    print(f"Requesting offset {offset}...")
    
    try:
        # Use the helper function!
        # live=False means it will use cache if it exists
        result = cached_get(
            service="chicago", 
            url=URL, 
            params=params, 
            headers=headers, 
            live=False, 
            retries=5  # It will retry up to 5 times if it hits a 503
        )
        
        data = result.data
        
        if result.source == "cache":
            print(f"  -> Loaded from cache (Age: {result.age_text()})")
        elif result.source == "stale-cache":
            print(f"  -> WARNING: API failed ({result.error}). Used stale cache.")
        else:
            print(f"  -> Fetched live from API.")

    except Exception as e:
        print(f"Fatal error at offset {offset}: {e}")
        break

    # If no data is returned, we have reached the end
    if not data:
        print("Finished retrieving all records.")
        break

    all_data.extend(data)
    print(f"Retrieved {len(all_data)} total records so far...")
    offset += limit

# Convert to DataFrame and Save
if all_data:
    df = pd.DataFrame(all_data)
    print(f"\nTotal records downloaded: {len(df)}")
    
    out_path = DATA_RAW_DIR / "chicago_incidents_2022_2024.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Data saved to {out_path}")
else:
    print("No data found.")