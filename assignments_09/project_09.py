import requests
import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from dotenv import load_dotenv
from supabase import create_client

#--- Step 1: Extract ---

url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 37.78,
    "longitude": -122.19,
    "start_date": "2023-01-01",
    "end_date": "2023-12-31",
    "daily": [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
    ],
    "timezone": "America/Los_Angeles",
}
response = requests.get(url, params=params)
response.raise_for_status()     #catches request erros
data = response.json()

#prints a summary of the response
print("Status code:", response.status_code)
print("Location:", data["latitude"], data["longitude"])
print("Timezone:", data["timezone"])
print("Variables:", list(data["daily"].keys()))
print("Days returned:", len(data["daily"]["time"]))

# --- Step 2: Transform ---
#Creates a list of daily wesather records
daily = data["daily"]

records = [
    {
        "date":               daily["time"][i],
        "temperature_2m_max": daily["temperature_2m_max"][i],
        "temperature_2m_min": daily["temperature_2m_min"][i],
        "precipitation_sum":  daily["precipitation_sum"][i],
        "wind_speed_10m_max":  daily["wind_speed_10m_max"][i],
        
    }
    for i in range(len(daily["time"]))
]

print("First Record:",records[0])
print("Last Record:", records[-1])


#For a full year, I expect 365 considering that 2023 wasn't a leap year.
print("Number of records:", len(records))
#After printing the toal number of records, I got 365 which matches my expectation.
#If the numbers differ, The start date and end date could explain the disprepancy.

#--- Step 3: Load ---
#upsert into weather_raw
load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

response = (
    supabase.table("weather_raw").upsert(records, on_conflict="date").execute()
)

print(f"Upserted: {len(response.data)} rows into weather_raw")

#Idempotent-> upsert matches rows on date, so re running updates exisitng rows instead of creating suplicate.

# --- Step 4: Verify ---

#total number of rows
count_response = supabase.table("weather_raw").select("date", count="exact").execute()
print(f"Total Number of rows in weather_raw, {count_response.count}")

#earliest and latest dates
earliest_record = supabase.table("weather_raw").select("date").order("date").limit(1).execute()
latest_record = supabase.table("weather_raw").select("date").order("date", desc=True).limit(1).execute()
print("Earliest Record", earliest_record.data[0]["date"])
print("Latest Record:", latest_record.data[0]["date"])

#rows for 2023-07-04(or the nearest date if that date is missing)
result = supabase.table("weather_raw").select("*").eq("date", "2023-07-04").execute()

if result.data:
    print("July 4 row:", result.data[0])
else:
    #get the next date after July 4
    result = supabase.table("weather_raw").select("*").gt("date", "2023-07-04").order("date").limit(1).execute()
    print("July 4 is missing. Next available row:", result.data)
    
    
# --- Project_09 Video ---
#[watch my project 8 walkthrough](https://youtu.be/07i_Mnr-uAw)
