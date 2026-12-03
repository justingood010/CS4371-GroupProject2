import streamlit as st
import pandas as pd
import json
from datetime import date, timedelta
import os
import sys
from pathlib import Path

# 1. Path Fix for Imports (Ensures src/ files can be found)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

# Import your Task functions
from monthlyOutlook import calculate_monthly_metrics, get_top_and_bottom_lists
from hotelSearch import search_hotels
from placesToVisit import build_task8
from bestMonths import best_months
from llm_utils import call_groq  

from dotenv import load_dotenv
load_dotenv()

# Set up directories
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
PROCESSED_DATA = "data/processed/neighbourhood_month.parquet"

st.set_page_config(page_title="Chicago Trip Planner", layout="wide")

# ==========================================
# 2. SESSION STATE & SIDEBAR
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", ["Chat Page", "Map Page"])
    st.divider()
    if st.button("Start New Conversation"):
        st.session_state.messages = []
        st.rerun()

# ==========================================
# 3. SELF-HEALING & CACHED API WRAPPERS
# ==========================================
def ensure_task2_outputs(month):
    """Checks if the Task 2 CSV exists. If not, generates it using the Task 2 functions."""
    if not month:
        return
        
    csv_path = OUTPUT_DIR / f"t2_outlook_{month.lower()}.csv"
    if not csv_path.exists():
        print(f"Generating missing Task 2 output for {month}...")
        try:
            df = pd.read_parquet(PROCESSED_DATA)
            month_num = pd.to_datetime(month, format='%B').month
            metrics = calculate_monthly_metrics(df, month_num)
            table = get_top_and_bottom_lists(metrics)
            table.to_csv(csv_path, index=False)
        except Exception as e:
            print(f"Failed to generate Task 2 output: {e}")

@st.cache_data(show_spinner=False)
def get_cached_hotels(check_in_str, nights, guests, budget, month):
    # Make sure Task 2 CSV exists so hotelSearch doesn't skip the top-5 check
    ensure_task2_outputs(month)
    
    check_in_dt = date.fromisoformat(check_in_str)
    # Limiting to 20 hotels for faster web app loading
    results = search_hotels(check_in_dt, nights, guests, budget, month, max_hotels=20)
    return results["table"], results["message"]

@st.cache_data(show_spinner=False)
def get_cached_attractions(month, budget):
    results = build_task8(month, budget, with_summary=True)
    return results

@st.cache_data(show_spinner=False)
def get_cached_best_months():
    # Adjust path if your temperature CSV is located elsewhere
    temps_path = "data/raw/city_temperature.csv" 
    if not os.path.exists(temps_path):
        # Fallback paths based on your bestMonths.py
        for p in ["data/city_temperature.csv", "city_temperature.csv"]:
            if os.path.exists(p):
                temps_path = p
                break
                
    table = best_months(temps_path)
    return table

# ==========================================
# 4. LLM PARSING HELPER
# ==========================================
def extract_intent(user_prompt):
    """Uses the LLM to turn a natural language prompt into a JSON payload."""
    system_prompt = """
    You are an API router. Extract the user's intent into a JSON object. 
    Return ONLY valid JSON, no markdown formatting.
    Possible fields:
    - task: "hotels", "attractions", "crime_outlook", or "best_months"
    - month: (e.g., "July", "December")
    - budget: (number, nightly hotel budget)
    - check_in: (YYYY-MM-DD format, must be in the future)
    - nights: (number of nights to stay)
    - guests: (number of guests)
    If a field is not mentioned, omit it from the JSON. Do not make up dates.
    """
    try:
        response_text, _ = call_groq(system_prompt, user_prompt)
        response_text = response_text.replace("```json", "").replace("```", "").strip()
        return json.loads(response_text)
    except Exception as e:
        return {"error": f"Could not parse request: {e}"}

# ==========================================
# 5. MAP PAGE LOGIC
# ==========================================
if page == "Map Page":
    st.header("Map View")
    
    all_months = [
        "January", "February", "March", "April", "May", "June", 
        "July", "August", "September", "October", "November", "December"
    ]
    map_month = st.selectbox("Select Month", all_months, index=6) # index=6 defaults to July
    
    map_budget = st.slider("Nightly Budget ($)", 50, 500, 150)
    
    if st.button("Generate Map Data"):
        with st.spinner("Fetching hotels and attractions (this takes a moment the first time)..."):
            future_date = (date.today() + timedelta(days=30)).isoformat()
            
            # Fetch data
            hotels_df, status_msg = get_cached_hotels(future_date, 1, 2, map_budget, map_month)
            task8_results = get_cached_attractions(map_month, map_budget)
            
            # --- THE FIX: Filter hotels by the slider budget ---
            hotels_df = hotels_df[hotels_df["cheapest_nightly"] <= map_budget]
            
            attractions_df = task8_results["top10"]
            
            # Filter out missing coordinates
            hotels_df = hotels_df.dropna(subset=["latitude", "longitude"])
            attractions_df = attractions_df.dropna(subset=["latitude", "longitude"])
            
            # --- MAP RENDERING ---
            h_map = hotels_df[["latitude", "longitude"]].copy()
            h_map["color"] = "#FF0000" # Red Hex
            
            a_map = attractions_df[["latitude", "longitude"]].copy()
            a_map["color"] = "#0000FF" # Blue Hex
            
            combined_map_df = pd.concat([h_map, a_map], ignore_index=True)
            combined_map_df["color"] = pd.Categorical(combined_map_df["color"])
            
            st.write(f"### Map of Top Hotels (Red) and Attractions (Blue) for {map_month}")
            
            if not combined_map_df.empty:
                st.map(
                    combined_map_df,
                    latitude="latitude",
                    longitude="longitude",
                    color="color",
                    size=50
                )
                st.markdown("🔴 **Hotels** | 🔵 **Attractions**")
            else:
                st.info("No coordinates found to map.")
            
            st.caption("Map credits: OpenStreetMap")
            
            # --- TABLES BELOW THE MAP ---
            
            # 1. Top 10 Places Table
            st.write(f"### Top 10 Places to Visit for {map_month}")
            top10_cols = ["rank", "name", "type", "neighbourhood", "cheapest_nightly_within_1km", "score"]
            available_top10_cols = [c for c in top10_cols if c in attractions_df.columns]
            st.dataframe(task8_results["top10"][available_top10_cols])
            
            # 2. Top 5 Neighbourhoods Table
            st.write(f"### Top 5 Neighbourhoods for {map_month}")
            st.dataframe(task8_results["top5"][["neighbourhood", "score", "hotels_in_budget", "avg_incidents_month"]])

# ==========================================
# 6. CHAT PAGE LOGIC
# ==========================================
elif page == "Chat Page":
    st.header("Chicago Trip Planner Assistant")
    
    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "data_table" in msg and msg["data_table"] is not None:
                st.dataframe(msg["data_table"])

    # Chat input
    if prompt := st.chat_input("Ask me about hotels, crime stats, attractions, or the best months to visit..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Understanding your request..."):
                intent = extract_intent(prompt)
                
                # --- Validation & Follow-up logic ---
                if "error" in intent:
                    st.error(intent["error"])
                    st.session_state.messages.append({"role": "assistant", "content": intent["error"]})
                    st.stop()
                    
                task = intent.get("task")
                month = intent.get("month")
                
                # Check for missing required fields
                if task == "hotels" and ("check_in" not in intent or "budget" not in intent):
                    msg = "I can help find hotels! Could you please tell me your **check-in date** (YYYY-MM-DD) and your **nightly budget**?"
                    st.markdown(msg)
                    st.session_state.messages.append({"role": "assistant", "content": msg})
                    st.stop()
                
                # --- Execution ---
                with st.spinner("Fetching data and building answer..."):
                    try:
                        # TASK 2: Crime Outlook
                        if task == "crime_outlook" and month:
                            df = pd.read_parquet(PROCESSED_DATA)
                            month_num = pd.to_datetime(month, format='%B').month
                            metrics = calculate_monthly_metrics(df, month_num)
                            table = get_top_and_bottom_lists(metrics)
                            
                            msg = f"Here is the reported incident outlook for {month}."
                            st.markdown(msg)
                            st.dataframe(table)
                            st.session_state.messages.append({"role": "assistant", "content": msg, "data_table": table})

                        # TASK 4: Hotels
                        elif task == "hotels":
                            check_in_dt = date.fromisoformat(intent["check_in"])
                            budget = float(intent["budget"])
                            nights = int(intent.get("nights", 1))
                            
                            table, status_msg = get_cached_hotels(intent["check_in"], nights, 2, budget, month)
                            
                            in_budget_table = table[table["cheapest_nightly"] <= budget].sort_values("cheapest_nightly")
                            
                            if in_budget_table.empty:
                                min_price = table['cheapest_nightly'].min()
                                price_text = f"${min_price:.2f}" if pd.notna(min_price) else "unavailable"
                                msg = f"I searched for hotels for your dates, but unfortunately I couldn't find any under your **${budget:.0f}** budget. \n\nThe cheapest I found was **{price_text}**. Would you like to increase your budget?"
                                st.markdown(msg)
                                st.session_state.messages.append({"role": "assistant", "content": msg})
                            else:
                                msg = status_msg + f"\n\nHere are the top hotels under your **${budget:.0f}** budget:"
                                st.markdown(msg)
                                display_cols = ["hotel", "neighbourhood", "cheapest_site", "cheapest_nightly", "total_stay"]
                                st.dataframe(in_budget_table[display_cols].head(10))
                                st.session_state.messages.append({"role": "assistant", "content": msg, "data_table": in_budget_table[display_cols].head(10)})

                        # TASK 6: Best Months
                        elif task == "best_months":
                            table = get_cached_best_months()
                            top3 = table[table["recommended"] == True]
                            
                            msg = "Based on a combination of comfortable weather and lower reported incident totals, here are the best months to visit Chicago:"
                            st.markdown(msg)
                            
                            display_cols = ["rank", "month_name", "avg_temp_f", "avg_city_incidents", "score"]
                            st.dataframe(top3[display_cols])
                            
                            st.session_state.messages.append({
                                "role": "assistant", 
                                "content": msg, 
                                "data_table": top3[display_cols]
                            })

                        # TASK 8: Attractions
                        elif task == "attractions" and month:
                            budget = float(intent.get("budget", 200))
                            results = get_cached_attractions(month, budget)
                            
                            if results["summary"]:
                                st.markdown(results["summary"])
                                msg = results["summary"]
                            else:
                                msg = "Here are the top attractions (LLM summary failed validation):"
                                st.markdown(msg)
                                
                            st.write("### Top 10 Places")
                            top10_cols = ["rank", "name", "type", "neighbourhood", "score"]
                            st.dataframe(results["top10"][top10_cols])
                            
                            st.session_state.messages.append({"role": "assistant", "content": msg, "data_table": results["top10"][top10_cols]})
                            
                        else:
                            # Out-of-scope response
                            msg = "I'm not sure how to answer that. I can help with **hotels**, **attractions**, a **crime outlook** for a specific month, or the **best months to visit**."
                            st.markdown(msg)
                            st.session_state.messages.append({"role": "assistant", "content": msg})
                            
                    except Exception as e:
                        error_msg = f"An error occurred while processing your request: {e}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})