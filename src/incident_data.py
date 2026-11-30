"""
Helpers that read the Task 1 table (neighbourhood_month.parquet) for Tasks 6 and 8.

Expected columns (from IncidentCleaning.py):
  community_area, year, month, total_incidents, incidents_persons,
  incidents_property, incidents_other, top_3_offences
"""
from pathlib import Path

import pandas as pd

CANDIDATE_PATHS = [
    Path("outputs/neighbourhood_month.parquet"),
    Path("data/processed/neighbourhood_month.parquet"),
]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def month_number(month):
    """'July', 'jul' or 7 -> 7"""
    if isinstance(month, int) or str(month).isdigit():
        m = int(month)
    else:
        matches = [i + 1 for i, name in enumerate(MONTHS) if name.lower().startswith(str(month).lower()[:3])]
        if not matches:
            raise ValueError(f"Unknown month {month!r}")
        m = matches[0]
    if not 1 <= m <= 12:
        raise ValueError(f"Month must be 1-12, got {m}")
    return m


def load_neighbourhood_month():
    for p in CANDIDATE_PATHS:
        if p.exists():
            df = pd.read_parquet(p)
            break
    else:
        raise FileNotFoundError(
            "neighbourhood_month.parquet not found in outputs/ or data/processed/. "
            "Run src/IncidentExtract.py and src/IncidentCleaning.py (Task 1) first.")
    df["community_area"] = pd.to_numeric(df["community_area"], errors="coerce")
    # Chicago has community areas 1-77; anything else (e.g. 0) is not a real area
    df = df[df["community_area"].between(1, 77)].copy()
    df["community_area"] = df["community_area"].astype(int)
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    return df


def area_month_average(df, month):
    """
    Average reported incidents per community area in the chosen month across the years
    in the data (2022-2024). A month with no row counts as 0 incidents for that year.
    """
    m = month_number(month)
    n_years = df["year"].nunique()
    sub = df[df["month"] == m]
    sums = sub.groupby("community_area")[["total_incidents", "incidents_persons",
                                          "incidents_property"]].sum()
    out = (sums / n_years).reset_index().rename(columns={
        "total_incidents": "avg_incidents_month",
        "incidents_persons": "avg_persons_month",
        "incidents_property": "avg_property_month"})
    return out


def city_month_average(df):
    """City-wide incident total for each calendar month, averaged over the years (Task 6)."""
    per_year_month = df.groupby(["year", "month"])["total_incidents"].sum().reset_index()
    out = per_year_month.groupby("month")["total_incidents"].mean().reset_index()
    return out.rename(columns={"total_incidents": "avg_city_incidents"})
