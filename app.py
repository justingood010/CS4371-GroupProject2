import streamlit as st
import pandas as pd
import json
from datetime import date, timedelta
import os
import sys
from pathlib import Path

# 1. Path Fix for Imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

# Import your Task functions
from monthlyOutlook import calculate_monthly_metrics, get_top_and_bottom_lists
from hotelSearch import search_hotels
from placesToVisit import build_task8
from bestMonths import best_months
from llm_utils import call_groq, grounded_summary  # Added grounded_summary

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

if "active_search" not in st.session_state:
    st.session_state.active_search = {}

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", ["Chat Page", "Map Page"])
    st.divider()
    if st.button("Start New Conversation"):
        st.session_state.messages = []
        st.session_state.active_search = {} # Clear the active search
        if "last_hotel_search" in st.session_state:
            del st.session_state["last_hotel_search"]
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
    temps_path = "data/raw/city_temperature.csv" 
    if not os.path.exists(temps_path):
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
    # 1. Get today's date to help the LLM calculate relative dates
    today_str = date.today().isoformat()
    
    system_prompt = f"""
    You are an API router. Extract the user's intent into a JSON object. 
    Return ONLY valid JSON, no markdown formatting.
    
    Today's date is {today_str}. 
    If the user mentions a date (like "July 7th 2027", "next weekend", "tomorrow"), 
    you MUST calculate the actual calendar date and format it strictly as YYYY-MM-DD.
    
    Possible fields:
    - task: "hotels", "attractions", "crime_outlook", or "best_months"
    - month: (e.g., "July", "December")
    - budget: (number, nightly hotel budget)
    - check_in: (YYYY-MM-DD format, must be in the future)
    - nights: (number of nights to stay)
    - guests: (number of guests)
    
    If a field is not mentioned, omit it from the JSON. 
    IMPORTANT: Use the Active Search Memory below to keep track of previous details. 
    If the user says "increase the budget", keep the previously mentioned task, month, and check_in dates, and just update the budget.
    """
    
    # Combine memory and current prompt
    user_content = f"Current Active Search Memory: {json.dumps(st.session_state.active_search)}\n\nUser Message: {user_prompt}"

    try:
        response_text, _ = call_groq(system_prompt, user_content)
        response_text = response_text.replace("```json", "").replace("```", "").strip()
        new_intent = json.loads(response_text)
        
        # Merge the new intent with the active search memory
        merged_intent = {**st.session_state.active_search, **new_intent}
        
        # --- NEW VALIDATION: Ensure the LLM actually output a valid date ---
        if "check_in" in merged_intent:
            try:
                # This will crash if the LLM wrote something like "July 7th 2027"
                # We force it to be YYYY-MM-DD
                date.fromisoformat(merged_intent["check_in"])
            except ValueError:
                # If the LLM failed to format it, we can't use it. 
                # Remove it so the app asks the user to clarify.
                del merged_intent["check_in"] 
                
        st.session_state.active_search = merged_intent
        return merged_intent
        
    except Exception as e:
        return {"error": f"Could not parse request: {e}"}

# ==========================================
# 5. MAP PAGE LOGIC
# ==========================================
if page == "Map Page":
    st.header("Map View")
    
    all_months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    
    # Defaults
    default_month = "July"
    default_budget = 150
    default_date = (date.today() + timedelta(days=30)).isoformat()

    # Check if we have a previous search in memory from the Chat Page
    if "last_hotel_search" in st.session_state:
        default_date = st.session_state["last_hotel_search"]["check_in"]
        default_budget = int(st.session_state["last_hotel_search"]["budget"])
        default_month = st.session_state["last_hotel_search"]["month"]
        st.info(f"Showing map for your last chat search: Check-in {default_date}")
    
    map_month = st.selectbox("Select Month", all_months, index=all_months.index(default_month))
    map_budget = st.slider("Nightly Budget ($)", 50, 500, default_budget)
    
    if st.button("Generate Map Data"):
        with st.spinner("Fetching hotels and attractions..."):
            future_date = default_date
            hotels_df, status_msg = get_cached_hotels(future_date, 1, 2, map_budget, map_month)
            task8_results = get_cached_attractions(map_month, map_budget)
            
            # Filter by budget & coords
            hotels_df = hotels_df[hotels_df["cheapest_nightly"] <= map_budget]
            attractions_df = task8_results["top10"]
            hotels_df = hotels_df.dropna(subset=["latitude", "longitude"])
            attractions_df = attractions_df.dropna(subset=["latitude", "longitude"])
            
            # --- MAP RENDERING ---
            h_map = hotels_df[["latitude", "longitude"]].copy()
            h_map["color"] = "#FF0000"
            a_map = attractions_df[["latitude", "longitude"]].copy()
            a_map["color"] = "#0000FF"
            
            combined_map_df = pd.concat([h_map, a_map], ignore_index=True)
            combined_map_df["color"] = pd.Categorical(combined_map_df["color"])
            
            st.write(f"### Map of Top Hotels (Red) and Attractions (Blue) for {map_month}")
            if not combined_map_df.empty:
                st.map(combined_map_df, latitude="latitude", longitude="longitude", color="color")
                st.markdown("🔴 **Hotels** | 🔵 **Attractions**")
            else:
                st.info("No coordinates found to map.")
            
            st.caption("Map credits: OpenStreetMap")
            
            # --- TABLES BELOW THE MAP ---
            st.write(f"### Top 10 Places to Visit for {map_month}")
            top10_cols = ["rank", "name", "type", "neighbourhood", "cheapest_nightly_within_1km", "score"]
            available_top10_cols = [c for c in top10_cols if c in attractions_df.columns]
            
            attr_rename = {
                "rank": "Rank", "name": "Place Name", "type": "Type", 
                "neighbourhood": "Neighbourhood", "cheapest_nightly_within_1km": "Cheapest Hotel Nearby ($)", "score": "Score"
            }
            st.dataframe(task8_results["top10"][available_top10_cols].rename(columns=attr_rename), hide_index=True)
            st.caption("Source: OpenStreetMap Overpass API & City of Chicago Open Data Portal.")
            
            st.write(f"### Top 5 Neighbourhoods for {map_month}")
            hood_rename = {
                "neighbourhood": "Neighbourhood", "score": "Score", 
                "hotels_in_budget": "Hotels in Budget", "avg_incidents_month": "Avg Incidents"
            }
            st.dataframe(task8_results["top5"][["neighbourhood", "score", "hotels_in_budget", "avg_incidents_month"]].rename(columns=hood_rename), hide_index=True)
            st.caption("Source: OpenStreetMap & City of Chicago Open Data Portal.")

# ==========================================
# 6. CHAT PAGE LOGIC
# ==========================================
elif page == "Chat Page":
    st.header("Chicago Trip Planner Assistant")
    
    # Render Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
            # Check if the table is a dictionary (multiple tables)
            if "data_table" in msg and isinstance(msg["data_table"], dict):
                st.write("#### Most Incidents")
                top_df = msg["data_table"]["top"].rename(columns={
                    "community_area": "Community Area", "avg_incidents": "Avg Incidents",
                    "seasonal_change_ratio": "Seasonal Ratio", "person_share_pct": "Person Share (%)", "property_share_pct": "Property Share (%)"
                })
                st.dataframe(top_df, hide_index=True)
                
                st.write("#### Fewest Incidents")
                bottom_df = msg["data_table"]["bottom"].rename(columns={
                    "community_area": "Community Area", "avg_incidents": "Avg Incidents",
                    "seasonal_change_ratio": "Seasonal Ratio", "person_share_pct": "Person Share (%)", "property_share_pct": "Property Share (%)"
                })
                st.dataframe(bottom_df, hide_index=True)
                
            # Otherwise, render the single table normally
            elif "data_table" in msg and msg["data_table"] is not None:
                st.dataframe(msg["data_table"], hide_index=True)
                
            if "caption" in msg:
                st.caption(msg["caption"])

    # Chat input
    if prompt := st.chat_input("Ask me about hotels, crime stats, attractions, or the best months to visit..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Understanding your request..."):
                intent = extract_intent(prompt)
                
                if "error" in intent:
                    st.error(intent["error"])
                    st.session_state.messages.append({"role": "assistant", "content": intent["error"]})
                    st.stop()
                    
                task = intent.get("task")
                month = intent.get("month")
                
                if task == "hotels" and ("check_in" not in intent or "budget" not in intent):
                    msg = "I can help find hotels! Could you please tell me your **check-in date** (YYYY-MM-DD) and your **nightly budget**?"
                    st.markdown(msg)
                    st.session_state.messages.append({"role": "assistant", "content": msg})
                    st.stop()
                
                with st.spinner("Fetching data and building answer..."):
                    try:
                        # TASK 2: Crime Outlook
                        if task == "crime_outlook" and month:
                            df = pd.read_parquet(PROCESSED_DATA)
                            month_num = pd.to_datetime(month, format='%B').month
                            metrics = calculate_monthly_metrics(df, month_num)

                            # Map community area numbers to names using the geojson file
                            geojson_path = "data/raw/community_areas.geojson"
                            try:
                                with open(geojson_path, "r") as f:
                                    geojson_data = json.load(f)
                                
                                area_map = {}
                                for feature in geojson_data["features"]:
                                    props = feature["properties"]
                                    
                                    # Get the number and name
                                    num = props.get("area_num_1")
                                    name = props.get("community")
                                    
                                    if num is not None and name is not None:
                                        # Convert to int, then string to guarantee exact match
                                        area_map[str(int(num))] = name.title()
                                
                                # Convert the pandas column to string, removing the '.0'
                                metrics['community_area'] = metrics['community_area'].astype(float).astype(int).astype(str)
                                
                                # Apply the map
                                metrics['community_area'] = metrics['community_area'].map(area_map).fillna(metrics['community_area'])
                                
                            except Exception as e:
                                st.error(f"Failed to map names! Error: {e}")
                                print(f"Failed to map names! Error: {e}")
                            
                            # 1. Get the full metrics table
                            full_metrics = metrics.copy()
                            
                            # 2. Extract the top 5 and bottom 5
                            top5_areas = full_metrics.nlargest(5, 'avg_incidents')['community_area'].tolist()
                            bottom5_areas = full_metrics.nsmallest(5, 'avg_incidents')['community_area'].tolist()
                            
                            # 3. Filter the full metrics table
                            top_display = full_metrics[full_metrics['community_area'].isin(top5_areas)].sort_values('avg_incidents', ascending=False)
                            bottom_display = full_metrics[full_metrics['community_area'].isin(bottom5_areas)].sort_values('avg_incidents', ascending=True)
                            
                            msg = f"Here is the reported incident outlook for {month}."
                            st.markdown(msg)
                            
                            # We use "Neighbourhood" for the header, and title-case the names
                            rename_dict = {
                                "community_area": "Neighbourhood",
                                "avg_incidents": "Avg Incidents",
                                "seasonal_change_ratio": "Seasonal Ratio",
                                "person_share_pct": "Person Share (%)",
                                "property_share_pct": "Property Share (%)"
                            }
                            
                            st.write(f"#### Neighbourhoods with the Most Incidents in {month}")
                            st.dataframe(top_display.rename(columns=rename_dict), hide_index=True)
                            
                            st.write(f"#### Neighbourhoods with the Fewest Incidents in {month}")
                            st.dataframe(bottom_display.rename(columns=rename_dict), hide_index=True)
                            
                            caption = "Source: City of Chicago Open Data Portal (2022–2024)."
                            st.caption(caption)
                            
                            # Save BOTH tables to chat history
                            st.session_state.messages.append({
                                "role": "assistant", 
                                "content": msg, 
                                "data_table": {
                                    "top": top_display.rename(columns=rename_dict),
                                    "bottom": bottom_display.rename(columns=rename_dict)
                                },
                                "caption": caption
                            })

                        # TASK 4: Hotels
                        elif task == "hotels":
                            check_in_dt = date.fromisoformat(intent["check_in"])
                            budget = float(intent["budget"])
                            nights = int(intent.get("nights", 1))
                            
                            st.session_state["last_hotel_search"] = {"check_in": intent["check_in"], "budget": budget, "month": month}
                            
                            table, status_msg = get_cached_hotels(intent["check_in"], nights, 2, budget, month)
                            in_budget_table = table[table["cheapest_nightly"] <= budget].sort_values("cheapest_nightly")
                            
                            if in_budget_table.empty:
                                min_price = table['cheapest_nightly'].min()
                                price_text = f"${min_price:.2f}" if pd.notna(min_price) else "unavailable"
                                msg = f"I searched for hotels for your dates, but unfortunately I couldn't find any under your **${budget:.0f}** budget. \n\nThe cheapest I found was **{price_text}**. Would you like to increase your budget?"
                                st.markdown(msg)
                                st.session_state.messages.append({"role": "assistant", "content": msg})
                            else:
                                # --- TASK 5 REQUIREMENT: Grounded LLM Summary ---
                                payload = in_budget_table[["hotel", "neighbourhood", "cheapest_site", "cheapest_nightly", "total_stay"]].head(10).to_dict(orient="records")
                                task_text = f"Write a short traveler-friendly summary of these hotels within a ${budget:.0f} budget."
                                summary, logs = grounded_summary(task_text, payload, max_attempts=3)
                                
                                if summary:
                                    st.markdown(summary)
                                    msg = summary
                                else:
                                    msg = status_msg + f"\n\nHere are the top hotels under your **${budget:.0f}** budget (LLM summary failed validation):"
                                    st.markdown(msg)
                                
                                display_cols = ["hotel", "neighbourhood", "cheapest_site", "cheapest_nightly", "total_stay", "retrieved_at", "price_source", "price_age"]
                                cols_to_show = [c for c in display_cols if c in in_budget_table.columns]
                                
                                hotel_rename = {
                                    "hotel": "Hotel Name", "neighbourhood": "Neighbourhood", "cheapest_site": "Cheapest Site",
                                    "cheapest_nightly": "Nightly Rate ($)", "total_stay": "Total Stay ($)",
                                    "retrieved_at": "Retrieved At", "price_source": "Source", "price_age": "Age"
                                }
                                
                                hotel_display = in_budget_table[cols_to_show].rename(columns=hotel_rename)
                                st.dataframe(hotel_display.head(10), hide_index=True)
                                
                                caption = "Source: Xotelo Hotel API."
                                if "price_age" in in_budget_table.columns:
                                    age = in_budget_table.iloc[0]["price_age"]
                                    source = in_budget_table.iloc[0]["price_source"]
                                    caption = f"Hotel prices retrieved from Xotelo (Status: {source}, Age: {age})."
                                st.caption(caption)
                                
                                st.session_state.messages.append({
                                    "role": "assistant", "content": msg, 
                                    "data_table": hotel_display.head(10), "caption": caption
                                })

                        # TASK 6: Best Months
                        elif task == "best_months":
                            table = get_cached_best_months()
                            top3 = table[table["recommended"] == True]
                            
                            # --- TASK 5 REQUIREMENT: Grounded LLM Summary ---
                            payload = top3[["rank", "month_name", "avg_temp_f", "avg_city_incidents"]].to_dict(orient="records")
                            task_text = "Write a short summary recommending the top 3 best months to visit Chicago based on weather and incident totals."
                            summary, logs = grounded_summary(task_text, payload, max_attempts=3)
                            
                            if summary:
                                st.markdown(summary)
                                msg = summary
                            else:
                                msg = "Here are the best months based on our data (LLM summary failed validation):"
                                st.markdown(msg)
                                
                            display_cols = ["rank", "month_name", "avg_temp_f", "avg_city_incidents", "score"]
                            best_rename = {
                                "rank": "Rank", "month_name": "Month", "avg_temp_f": "Avg Temp (°F)",
                                "avg_city_incidents": "Avg City Incidents", "score": "Score"
                            }
                            best_display = top3[display_cols].rename(columns=best_rename)
                            st.dataframe(best_display, hide_index=True)
                            
                            caption = "Source: City of Chicago Open Data Portal (incidents) & city_temperature.csv (temps)."
                            st.caption(caption)
                            
                            st.session_state.messages.append({
                                "role": "assistant", "content": msg, 
                                "data_table": best_display, "caption": caption
                            })

                        # TASK 8: Attractions
                        elif task == "attractions" and month:
                            budget = float(intent.get("budget", 200))
                            results = get_cached_attractions(month, budget)
                            
                            # Note: build_task8 already runs grounded_summary internally!
                            if results["summary"]:
                                st.markdown(results["summary"])
                                msg = results["summary"]
                            else:
                                msg = "Here are the top attractions (LLM summary failed validation):"
                                st.markdown(msg)
                                
                            st.write("### Top 10 Places")
                            top10_cols = ["rank", "name", "type", "neighbourhood", "cheapest_nightly_within_1km", "score"]
                            available_top10_cols = [c for c in top10_cols if c in results["top10"].columns]
                            
                            attr_rename = {
                                "rank": "Rank", "name": "Place Name", "type": "Type", 
                                "neighbourhood": "Neighbourhood", "cheapest_nightly_within_1km": "Cheapest Hotel Nearby ($)", "score": "Score"
                            }
                            attr_display = results["top10"][available_top10_cols].rename(columns=attr_rename)
                            st.dataframe(attr_display, hide_index=True)
                            
                            caption = "Source: OpenStreetMap Overpass API & City of Chicago Open Data Portal."
                            st.caption(caption)
                            
                            st.session_state.messages.append({
                                "role": "assistant", "content": msg, 
                                "data_table": attr_display, "caption": caption
                            })
                            
                        else:
                            # Out-of-scope response
                            msg = "I'm not sure how to answer that. I can help with **hotels**, **attractions**, a **crime outlook** for a specific month, or the **best months to visit**."
                            st.markdown(msg)
                            st.session_state.messages.append({"role": "assistant", "content": msg})
                            
                    except Exception as e:
                        error_msg = f"An error occurred while processing your request: {e}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})