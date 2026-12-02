"""
Task 2: Monthly Neighbourhood Outlook
-------------------------------------
Analyzes crime data for a user-specified month (e.g., July). Calculates 
averages, seasonal changes, and person/property splits. Identifies the top 5, 
bottom 5, and most seasonal neighbourhoods, and uses an LLM (Groq) to generate 
a verified, traveler-friendly summary.

Inputs:
    - data/processed/neighbourhood_month.parquet
    - Environment variable: GROQ_API_KEY (from .env)
    - Command-line argument: --month <Month_Name>

Outputs:
    - outputs/t2_outlook_<month>.csv
    - outputs/t2_summary_<month>.md

Sample Run:
    python src/monthlyOutlook.py --month July
"""

import os
import pandas as pd
from datetime import datetime
import argparse

# Import the shared helper
from llm_utils import grounded_summary 

# 1. SETUP & CONFIG
PROCESSED_DATA = "data/processed/neighbourhood_month.parquet"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. DATA PROCESSING FUNCTIONS (Keep these exactly as they are)
def calculate_monthly_metrics(df, month_int):
    # ... (Your existing code here, no changes) ...
    all_areas = df['community_area'].unique()
    df_filtered = df[df['month'] == month_int]
    city_total_month = df_filtered['total_incidents'].sum()
    
    chosen_month_avg = df_filtered.groupby('community_area')['total_incidents'].mean().reindex(all_areas)
    city_share = (df_filtered.groupby('community_area')['total_incidents'].sum() / city_total_month * 100).reindex(all_areas)
    
    overall_avg = df.groupby('community_area')['total_incidents'].mean().reindex(all_areas)
    seasonal_change = chosen_month_avg / overall_avg

    persons_avg = df_filtered.groupby('community_area')['incidents_persons'].mean().reindex(all_areas)
    property_avg = df_filtered.groupby('community_area')['incidents_property'].mean().reindex(all_areas)
    
    person_share = (persons_avg / chosen_month_avg) * 100
    property_share = (property_avg / chosen_month_avg) * 100

    result_df = pd.DataFrame({
        'community_area': all_areas,
        'avg_incidents': chosen_month_avg.values,
        'city_share_pct': city_share.values,
        'seasonal_change_ratio': seasonal_change.values,
        'person_share_pct': person_share.values,
        'property_share_pct': property_share.values
    })
    
    result_df.fillna(0, inplace=True)
    return result_df

def get_top_and_bottom_lists(df_metrics):
    # ... (Your existing code here, no changes) ...
    cols_incidents = ['community_area', 'avg_incidents', 'person_share_pct', 'property_share_pct']
    cols_seasonal = ['community_area', 'seasonal_change_ratio', 'person_share_pct', 'property_share_pct']

    top5 = df_metrics.nlargest(5, 'avg_incidents')[cols_incidents].copy()
    top5['list_reason'] = 'Highest Incidents'
    
    bottom5 = df_metrics.nsmallest(5, 'avg_incidents')[cols_incidents].copy()
    bottom5['list_reason'] = 'Fewest Incidents'
    
    seasonal5 = df_metrics.nlargest(5, 'seasonal_change_ratio')[cols_seasonal].copy()
    seasonal5['list_reason'] = 'Largest Seasonal Increase'

    combined = pd.concat([top5, bottom5, seasonal5], ignore_index=True)
    combined = combined[['list_reason', 'community_area', 'avg_incidents', 'seasonal_change_ratio', 'person_share_pct', 'property_share_pct']]
    combined = combined.astype(str).replace('nan', 'N/A')
    combined = combined.fillna("N/A")
    
    return combined

# 3. MAIN EXECUTION
def main(month_name):
    print(f"Processing data for {month_name}...")
    
    # Convert month name to integer
    month_int = datetime.strptime(month_name, "%B").month
    
    df = pd.read_parquet(PROCESSED_DATA)
    metrics_df = calculate_monthly_metrics(df, month_int)
    combined_df = get_top_and_bottom_lists(metrics_df)
    
    # Save CSV Output
    output_csv = f"{OUTPUT_DIR}/t2_outlook_{month_name.lower()}.csv"
    combined_df.to_csv(output_csv, index=False)
    print(f"Saved {output_csv}")
    
    # Convert to list of dictionaries
    llm_input_data = combined_df.to_dict(orient='records')
    
    # --- USE THE HELPER HERE ---
    # Define the task text that the helper will append the JSON to
    task_text = (
        f"Write a short, traveler-friendly summary of the Chicago neighborhood incident data for {month_name}. "
        "Note: 'person_share_pct' and 'property_share_pct' represent the percentage of total incidents in that neighborhood."
    )
    
    print("Calling LLM via grounded_summary...")
    summary, attempt_logs = grounded_summary(
        task_text=task_text, 
        payload=llm_input_data, 
        max_attempts=3
    )
    
    # Print the logs so you can see if it passed on the first try or had to retry
    for log in attempt_logs:
        print(f"  -> {log}")
        
    output_md = f"{OUTPUT_DIR}/t2_summary_{month_name.lower()}.md"
    
    if summary:
        # It passed the number check!
        with open(output_md, "w", encoding="utf-8") as f:
            f.write(summary)
        print("LLM Summary verified and saved!")
    else:
        # It failed all attempts, fallback to the table
        print("LLM failed verification. Showing the table alone.")
        with open(output_md, "w", encoding="utf-8") as f:
            f.write(combined_df.to_markdown(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Monthly Neighborhood Outlook.")
    parser.add_argument("--month", type=str, default="July", help="The month to analyze (e.g., 'July', 'December').")
    args = parser.parse_args()
    main(args.month)