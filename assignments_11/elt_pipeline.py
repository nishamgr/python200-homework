# Video for project_11: https://youtu.be/R0q7dxAld3s

import os

import sys
from pathlib import Path
import requests
from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, task
from supabase import create_client

from weather_model.classifier import WeatherClassifier
load_dotenv()

#config
CITY = "Oakland"
LATITUDE = 37.80
LONGITUDE = -122.27

START_DATE = "2023-01-01"
END_DATE = "2023-12-31"

#daily variables 
DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]
#open-meteo variable 
COLUMN_MAP = {
    "temperature_2m_max": "temperature_2m_max",
    "temperature_2m_min": "temperature_2m_min",
    "precipitation_sum": "precipitation_sum",
    "wind_speed_10m_max": "wind_speed_10m_max",
}

MODEL_PATH = "models/weather_classifier.pkl"
OPENAI_MODEL = "gpt-4o-mini"

FALLBACK_TEXT = "Recommendation unavailable."

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

def get_supabase():
    """Create and return a Supabase client"""
    return create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])

#Extract Task 
@task(retries=2, retry_delay_seconds=10)
def extract() -> list[dict]:
    """Fetch 2023 daily weather from Open-Meteo"""
    
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(DAILY_VARS),
        "timezone": "auto",
    }

    response = requests.get(
        ARCHIVE_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    daily = response.json()["daily"]
    #converts columnar API response into row dictionaries.
    rows = []

    for i, date in enumerate(daily["time"]):

        row = {"date": date}

        for var in DAILY_VARS:
            row[COLUMN_MAP[var]] = daily[var][i]

        rows.append(row)

    print(f"Extracted {len(rows)} records for {CITY}")
    return rows

#Load_raw task
@task(retries=2, retry_delay_seconds=5)
def load_raw(rows: list[dict]) -> int:
    """Upsert raw records into weather_raw. Safe to re-run"""

    supabase = get_supabase()

    result = ( supabase.table("weather_raw")
        .upsert(rows, on_conflict="date")
        .execute()
    )

    count = len(result.data)

    print(f"Upserted {count} rows into weather_raw")
    return count

def classify(classifier, row: dict):
    """ Run the WeatherClassifier on one record. Assumes predict() returns a Prediction object
    with .label and .probability attributes.
    """
    features = [row[col] for col in COLUMN_MAP.values()]

    prediction = classifier.predict(features)
    return prediction.label, prediction.probability

def recommend(client: OpenAI, row: dict, label) -> str:
    """Ask the LLM for a one-sentence recommendation; fall back on any error."""
    prompt = (
        "In one sentence, give a running recommendation for this day. "
        f"High {row['temperature_2m_max']}C, low {row['temperature_2m_min']}C, "
        f"precipitation {row['precipitation_sum']} mm, "
        f"max wind {row['wind_speed_10m_max']} km/h. "
        f"The classifier labeled it: {label}."
    )
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=80,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"LLM error for {row['date']}: {e}")
        return FALLBACK_TEXT
    
#transform task
@task
def transform(rows: list[dict]) -> list[dict]:
    """Classify + summarize only the dates not yet in weather_enriched."""
    supabase = get_supabase()

    #incremental check, skip dates that are already enriched
    existing = supabase.table("weather_enriched").select("date").execute()
    done_dates = {r["date"] for r in existing.data}
    todo = [r for r in rows if r["date"] not in done_dates]
    print(f"{len(done_dates)} already enriched, {len(todo)} to process")

    if not todo:
        return []

    classifier = WeatherClassifier(MODEL_PATH)
    client = OpenAI()  #reads OPENAI_API_KEY from the environment

    enriched = []
    for i, row in enumerate(todo, start=1):
        prediction = classifier.predict([row])[0]
        label = prediction.label
        probability = prediction.probability
        
        enriched.append(
            {
                "date": row["date"],
                "good_for_running": label in (True, 1, "good", "good_for_running"),
                "confidence": float(probability),
                "llm_summary": recommend(client, row, label),
            }
        )
        if i % 50 == 0:
            print(f"Processed {i}/{len(todo)} records")

    print(f"Transform complete: {len(enriched)} enrichment records")
    return enriched

#load_enriched task
@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records: list[dict]) -> int:
    """Upsert enrichment records into weather_enriched."""
    if not enrichment_records:
        print("No new enrichment records to load.")
        return 0

    supabase = get_supabase()
    result = (supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )
    count = len(result.data)
    print(f"Upserted {count} rows into weather_enriched")
    return count

#flow
@flow(log_prints=True)
def weather_etl_pipeline():
    rows = extract()
    load_raw(rows)
    enrichment_records = transform(rows)
    load_enriched(enrichment_records)
    print("Pipeline complete!")


if __name__ == "__main__":
    weather_etl_pipeline()







    
