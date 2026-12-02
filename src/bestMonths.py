"""
Task 6: best month to visit Chicago.

For each month:
  - average temperature 2020-2024 (city_temperature.csv from Homework 2/4, aggregated with Spark)
  - distance from a comfortable 70 F
  - the city's average monthly reported-incident total 2022-2024 (Task 1 table)

Scoring rule (0 to 1, higher is better):
  temp_score     = 1 - distance_from_70 / largest distance_from_70 of the 12 months
  incident_score = (most incidents - month's incidents) / (most incidents - fewest incidents)
  score          = 0.7 * temp_score + 0.3 * incident_score

Why these weights: weather affects every visitor on every day of the trip, while the city-wide
incident total changes much less from month to month and says little about one visitor's risk
(reported incidents are not the same as risk). So weather gets most of the weight and incidents
act as a tie-breaker between months with similar weather.

Run:     python src/bestMonths.py [--temps data/raw/city_temperature.csv]
Output:  outputs/t6_best_months.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).parent))
from incident_data import MONTHS, city_month_average, load_neighbourhood_month  # noqa: E402

COMFORT_F = 70.0
W_TEMP, W_INCIDENTS = 0.7, 0.3


def monthly_temperatures(spark, path):
    temps = spark.read.csv(str(path), header=True, inferSchema=True)
    chicago = temps.filter(
        (F.col("City") == "Chicago") & (F.col("State") == "Illinois") &
        F.col("Year").between(2020, 2024) &
        (F.col("AvgTemperature") > -90))          # -99 marks a missing reading
    by_month = (chicago.groupBy("Month")
                .agg(F.avg("AvgTemperature").alias("avg_temp_f"),
                     F.count("*").alias("days"))
                .orderBy("Month"))
    return by_month.toPandas().rename(columns={"Month": "month"})


def score_months(temps, incidents):
    t = temps.merge(incidents, on="month", how="inner")
    t["avg_temp_f"] = t["avg_temp_f"].round(1)
    t["distance_from_70f"] = (t["avg_temp_f"] - COMFORT_F).abs().round(1)
    t["avg_city_incidents"] = t["avg_city_incidents"].round(0).astype(int)

    t["temp_score"] = 1 - t["distance_from_70f"] / t["distance_from_70f"].max()
    rng = t["avg_city_incidents"].max() - t["avg_city_incidents"].min()
    t["incident_score"] = (t["avg_city_incidents"].max() - t["avg_city_incidents"]) / rng if rng else 1.0
    t["score"] = W_TEMP * t["temp_score"] + W_INCIDENTS * t["incident_score"]
    t[["temp_score", "incident_score", "score"]] = t[["temp_score", "incident_score", "score"]].round(3)

    t = t.sort_values("score", ascending=False).reset_index(drop=True)
    t["rank"] = range(1, len(t) + 1)
    t["recommended"] = t["rank"] <= 3
    t.insert(0, "month_name", [MONTHS[m - 1] for m in t["month"]])
    return t[["rank", "month_name", "month", "avg_temp_f", "distance_from_70f", "avg_city_incidents",
              "temp_score", "incident_score", "score", "recommended", "days"]]


def best_months(temps_path):
    """Importable for the Task 5 assistant: returns the ranked 12-month table."""
    spark = SparkSession.builder.appName("BestMonths").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        temps = monthly_temperatures(spark, temps_path)
    finally:
        spark.stop()
    incidents = city_month_average(load_neighbourhood_month())
    return score_months(temps, incidents)


def main():
    p = argparse.ArgumentParser(description="Task 6: best month to visit")
    p.add_argument("--temps", default=None, help="path to city_temperature.csv")
    args = p.parse_args()

    candidates = [args.temps] if args.temps else ["data/city_temperature.csv", "city_temperature.csv",
                                                   "data/raw/city_temperature.csv"]
    path = next((Path(c) for c in candidates if c and Path(c).exists()), None)
    if path is None:
        sys.exit("city_temperature.csv not found; pass --temps <path>")

    table = best_months(path)
    Path("outputs").mkdir(exist_ok=True)
    table.to_csv("outputs/t6_best_months.csv", index=False)
    print(table.drop(columns=["days"]).to_string(index=False))
    top = ", ".join(table[table["recommended"]]["month_name"])
    print(f"\nRecommended months: {top}")
    print(f"Scoring rule: score = {W_TEMP} x temp_score + {W_INCIDENTS} x incident_score (see file docstring)")
    print("Saved outputs/t6_best_months.csv")


if __name__ == "__main__":
    main()
