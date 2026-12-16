import os
import json

import joblib
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, task
from supabase import create_client
load_dotenv()  # reads .env and sets environment variables

from openai import OpenAI
openai_client = OpenAI()


SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
print("Client created OK")

#checks import path
from weather_model import WeatherClassifier 

#checls constructor
classifier = WeatherClassifier("models/weather_classifier.pkl")                 

#1: Incremental Read
def fetch_all(table, columns="*", page_size=1000):
    """Fetch every row, paging past  Supabase's 1000row default limit."""
    rows, start = [], 0
    while True:
        batch = (
            supabase.table(table).select(columns).range(start, start + page_size -1).execute().data
        )
        rows.extend(batch)
        if len(batch) < page_size:
            break
        start += page_size
    return rows
@task
def read():
    #fetches all the rows from weather_raw
    weather_raw = fetch_all("weather_raw")

    #fetched all dates already present in weather_enriched
    enriched_dates = {row["date"] for row in fetch_all("weather_enriched", "date")}

    #determine which records still need processing
    to_process = [row for row in weather_raw if row["date"] not in enriched_dates]

    #summary
    print(f"Raw records: {len(weather_raw)}")
    print(f"Already enriched: {len(enriched_dates)}")
    print(f"To process : {len(to_process)}")
    return to_process

#2:  ML Transform
@task
def classify(to_process):
    if not to_process:
        print("Nothing to classify.")
        return []
    #checks input types
    predictions = classifier.predict(to_process)
    #print("LABEL CHECK:", [(p.label, type(p.label).__name__, p.probability) for p in predictions])
    enrichment_records = [
        {
            "date": row["date"],
            "good_for_running": bool(pred.label),
            "confidence": round(float(pred.probability), 4),
            "llm_summary": None,
        }
        for row, pred in zip(to_process, predictions)
    ]   
    #summary of predictions
    good = sum(r["good_for_running"] for r in enrichment_records)
    confs = [r["confidence"] for r in enrichment_records]
    print(f"Classified good for running: {good} of {len(enrichment_records)}")
    print(f"Confidence range: {min(confs):.2f} to {max(confs):.2f}")
    return enrichment_records

#3:  LLM Transform
#prompt
SYSTEM_PROMPT = (
    "You are writing a one-sentence running recommendation for a daily weather summary app. "
    "You will receive weather conditions for a single day and a machine learning prediction "
    "about whether the day is good for running. "
    "Write exactly one sentence — direct, practical, and specific to the conditions. "
    "Do not use bullet points, headers, or phrases like 'Based on the data'."
)

def make_user_message(row, good_for_running, confidence):
    prediction_text = "good for running" if good_for_running else "not ideal for running"
    return (
        f"Date: {row['date']}\n"
        f"High: {row['temperature_2m_max']}°C, Low: {row['temperature_2m_min']}°C\n"
        f"Precipitation: {row['precipitation_sum']} mm\n"
        f"Max wind speed: {row['wind_speed_10m_max']} km/h\n"
        f"Model prediction: {prediction_text} (confidence: {confidence:.0%})"
    )
#calls the API once per day and stores the answer in that day's record
@task
def enrich(to_process, enrichment_records):
    if not enrichment_records:
        print("Nothing to enrich.")
        return []
    for i, record in enumerate(enrichment_records):
        raw_row = to_process[i]
        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": make_user_message(
                        raw_row, record["good_for_running"], record["confidence"]
                    )},
                ],
                max_tokens=100,
            )
            summary = response.choices[0].message.content.strip()
            record["llm_summary"] = summary or "Recommendation unavailable."
        except Exception as e:
            print(f"  API error on {record['date']}: {e}")
            record["llm_summary"] = "Recommendation unavailable."

        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1} / {len(enrichment_records)}")
        
    for r in enrichment_records[:3]:
        print(f"{r['date']} | good={r['good_for_running']} | conf={r['confidence']}")
        print(f"  {r['llm_summary']}")
    
        return enrichment_records
    
#4: Load
#upsert inserts new rows, or updates the row if that date already exits, so that rerunning the script never creates deuplicates
@task
def load(enrichment_records):
    if not enrichment_records:
        print("Upserted 0 rows into weather_enriched.")
        return
    db_response = ( supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )
    print(f"Upserted {len(db_response.data)} rows into weather_enriched.")

#5: Verify
def verify():
    rows = fetch_all("weather_enriched")
    print(f"\nTotal rows in weather_enriched: {len(rows)}")

    #five samples row
    print("Five sample rows:")
    for row in rows[:5]:
        print(f"  {row['date']} | good_for_running={row['good_for_running']} "
            f"| confidence={row['confidence']}")
        print(f"    {row['llm_summary']}")
    
    #no. of days classified good for running
    good_days = sum(1 for r in rows if r["good_for_running"])
    print(f"Days good for running: {good_days}")
   
    #good one: 2023-01-02. The summary matches the weather. It mentions the temperature (4.6 to 9.3°C), the heavy rain (20.5 mm) and the strong
    #wind, and it agrees with the model saying the day is not good for running.
    #Weaker one: 2023-01-01. The summary is correct but leaves things out. The real weather was 14.9°C high, 6.1°C low, 0 mm rain and 18.8 km/h wind.
    #The summary says "mild temperatures and no precipitation", which is true, but it gives no numbers and never mentions the wind. This might have
    #happened because the prompt only asks for one short sentence, so the LLM picked the two easiest facts and skipped the rest.
   
#7: Orchestrate with prefect
@flow(log_prints=True)
def weather_pipeline():
    to_process = read()
    enrichment_records = classify(to_process)
    enrichment_records = enrich(to_process, enrichment_records)
    load(enrichment_records)
    verify()
    
if __name__ == "__main__":
    weather_pipeline()
    
    
    
    
# Reflection 
#1 -> My classifier was trained on Oakland weather, my data is also from Oakland. I wouldn't trust its predictions for a different city, because each city has
#different weather and the model only learned what a good running day looks like in one place.
#If both weeks used the same city: I expect the predictions to be fairly acurate because the data comes from the city the model was trained on.
#2 -> The LLM can't override the classifier. It only writes the summary and is told the classifier's answer, so if the classifier is wrong, the summary will
#probably agree and sound sure.
#3 -> With 50,000 records, my main concern would be latency, because I call the API one record at a time and 365 already took a few minutes. I would send several
#calls at once and save to the database in small groups instead of all at the end.

# Project Video
#[watch my project 8 walkthrough](https://youtu.be/559axXyn3l0)