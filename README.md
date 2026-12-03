# CS4371 Group Project 2
SafeStay: An LLM-Assisted Trip Planner Built on Open City Data

## Table of Contents
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Task 1](#task-1-incident-data-pipeline-with-spark)
- [Task 2](#task-2-monthly-neighbourhood-outlook)
- [Task 3](#task-3-crime-levels-from-llms)
- [Task 4](#task-4-hotel-search)
- [Task 5](#task-5-natural-language-assistant-in-a-web-app)
- [Task 6](#task-6-best-month-to-visit)
- [Task 7](#task-7-evaluating-the-system)
- [Task 8](#task-8-places-to-visit)

## Features
* **Police Incident Reports:** Compares crime levels in specific neighborhoods.
* **Hotel Search:** Utilizes live booking prices to find the cheapest options.
* **Weather:** Compares historical weather data for different times of the year.
* **Nearby Attractions:** Provides recommendations for attractions near your hotel.

## Prerequisites
Python 3.11+

## Task 1: Incident Data Pipeline with Spark

### Obtain a City of Chicago API key
[Make a City of Chicago Data account](data.cityofchicago.org) and request a free App Token in the developer settings.

### Fill in Your App Token
Paste your App Token into `.env.example` and rename to `.env`

### Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\venv\Scripts\Activate.ps1
```

### Install Packages
```powershell
pip install -r requirements.txt
```

### Run Scripts
```powershell
python /src/IncidentCleaning.py
python /src/IncidentExtract.py
```

## Task 2: Monthly Neighbourhood Outlook

### Obtain an OpenAI API key
[Create a Groq account](https://console.groq.com) and request a free API key, then paste it into your `.env` file.

### Run Monthly Outlook Script
```powershell
python src/monthlyOutlook.py
```
## Task 3: Crime Levels from LLMs

### Obtain a Gemini API key
[Create a Google AI Studio account](https://aistudio.google.com/apikey) and request a free API key, then add it to your `.env` file as `GEMINI_API_KEY=your-key`. Task 3 also uses the Groq key from Task 2.

### Run LLM Ratings Script
Requires Task 1 to be run first. Add `--live` to ignore cached answers.
```powershell
python src/llmRatings.py
```

## Task 4: Hotel Search

### Download Neighbourhood Boundaries
Uses the same App Token as Task 1. Only needs to be run once.
```powershell
python src/CommunityAreas.py
```

### Run Hotel Search Script
Check-in must be a future date. Add `--live` to ignore cached prices.
```powershell
python src/hotelSearch.py --check-in 2027-03-12 --nights 3 --guests 2 --budget 180 --month July
```

## Task 5: Natural-Language Assistant in a Web App 

### Run the Web App
```powershell
python -m streamlit run app.py
```

## Task 6: Best Month to Visit

### Add Temperature Data
Place `city_temperature.csv` from Homework 2/4 in the `data` folder.

### Run Best Months Script
```powershell
python src/bestMonths.py --temps data/raw/city_temperature.csv
```

## Task 7: Evaluating the System

### Run Evaluation Script
Test requests are in `src/t7_test_set.json`. Results go to `outputs/t7_evaluation.csv`.
```powershell
python src/evaluateSystem.py
```

## Task 8: Places to Visit

### Run Places to Visit Script
Requires Tasks 1 and 4 to be run first, and a Groq API key in your `.env` file.
```powershell
python src/placesToVisit.py --months July December --budget 200
```
