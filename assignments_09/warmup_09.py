import os
from dotenv import load_dotenv
from supabase import create_client, Client

# --- Supabase Connection ---

# Q1)
#Two pieces of information supabase-py needs to connect to the project are:
#1: SUPABASE_URL (project URL)
#2: SUPABASE_KEY (API key)
#In the Supabase dashboard, the URL is in the "Connect" dialog at the top of the project, and the keys are under Project Settings -> API Keys
#They should never be hardcoded in a Python script because anyone who can see the code could use them to access my database.
#Which is why, I stored them in a .env file that is listed in .gitignore

#Q2)

def get_client() -> Client:
    """Create and return a Supabase client using credentials from .env."""
    load_dotenv()       #reads .env into enviroment variables
    
    #gets up the url and key
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    
    #checks that i have both. if one is missing raises ValueError
    if not url or not key:
        raise ValueError(
            "Missing SUPABASE_URL OR SUPABASE_KEY. Add both of your .env file."
        )
     # sets up the connection, and returns back  
    return create_client(url, key)
supabase = get_client() #runs all the steps and saves the connection as supabase

#Q3) 
#Row Level Security (RLS) controls which rows each user can see or change.
#Supabase turns it on for new tables. For this course, I disabled it on both tables so my scripts can read and write without setting up access policies.
#In a real app with private data, RLS should stay on.

# --- supabase-py CRUD ---

#Q1)
def insert_test_record(supabase):
    #row
    weather_row = {
        "date": "2026-11-09",
        "temperature_2m_max": 18.5,
        "temperature_2m_min": 11.2,
        "precipitation_sum": 0.0,
        "wind_speed_10m_max": 14.3, 
    }
    #adds the weather_raw table and saves the reply/ upsert so that it adds if row if the date is neew or updates it if dates already exists
    response = supabase.table("weather_raw").upsert(weather_row).execute()
    #shows the row that was added
    print(response.data)
    return response.data    #rhands the row back to whoever called the func
#connects to supabase using get_client() func
supabase= get_client()
insert_test_record(supabase)    #runs the func to insert the test row

#Q2)
def get_records_by_date_range(supabase, start, end):
        response = (supabase.table("weather_raw")
                    .select("*")  #gets all cols
                    .gte("date", start)
                    .lte("date", end)
                    .execute()            
        )
        return response.data
    #test
supabase = get_client()
records = get_records_by_date_range(supabase, "2026-11-01", "2026-11-30")
print(records)

#Q3)
#-> "insert" raises error if a row with the same primary key exists. This is a problem for pipeline that may
# run more than once on the same data. The solution is "upsert", which inserts a new row if the key is new and updates the existing 
#rnow if it is not. 
# I would choose insert when each date should only be added once, and I want an error to warn me about an accidental duplicate.
# I would choose upsert when my pipeline may rerun on the same dates, such as fetching last week's weather again.
#on_conflict="date" updates those rows, which makes the pipeline idempotent.

def safe_upsert(supabase, records):
    response = (supabase.table("weather_raw")
    .upsert(records, on_conflict="date")
    .execute()
    )
    #numbers of rows affected
    print(f"No. of rows affected", len(response.data))
#calls /runs the func
safe_upsert(supabase, records)
    
# --- Idempotency ---

#Idempotency matters for a data pipeline because it may need to run again, and rerunning it should not cause errors or duplicate rows.
#Example: my script is loading 7 days of weather and crashes after day 3.
#When I restart it with insert,  it hits a duplicate key error on day 1 andstops, so I only have days 1-3 and never get days 4-7.
#With upsert, days 1-3 are updated and days 4-7 are added, so I can rerun the script as often as I like and the table stays consistent.