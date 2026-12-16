
from prefect import task, get_run_logger

# --- Prefect ---

#Q1) 
#A @task -> is one small job in my pipeline, like "get the weather data" or "save rows to the database". Prefect keeps track of each task separately, so
#I can see if it worked or failed, and it can try again if it fails.
#A @flow -> is the main function that puts the tasks together. It decides what order the tasks run in. The flow is what I actually run, and Prefect shows it
#as one run in the UI.
#For the Celsius to Fahrenheit helper, I would NOT use @task. It just does math inside the computer. It doesn't use the internet or a database, so
#there is nothing that could fail and need a retry. Making it a task would add extra clutter for no reason. I would just use it as a normal function inside another task.

#Q2)
@task(name="call_api", retries=3, retry_delay_seconds=30)
def call_api():
    pass

#Q3)
#I would open the Prefect UI at http://localhost:4200 and click on Flow Runs. Then I would click on the run that failed and look at the transform task,
# since that is the one marked Failed. I would check its Logs.

#In the logs I would expect to find:
#-> an error message that says what went wrong, and the line of code where it happened (for example a wrong file path for the model, a missing
#column name, or a problem with the OpenAI API key)
#-> any print messages from before it failed, like "Processed 50/200", so I can see how far it got

#load_enriched never ran because it needs the output from transform, and transform failed, so Prefect skipped it. Extract and load_raw both
#Completed, so I know the raw weather data already got saved to the database and I only need to fix the transform step.

# --- Production Patterns ---

#raise_for_status() checks the response and raises an error (HTTPError) if the status code is a 4xx or 5xx. That error makes the Prefect task fail, so Prefect
# can retry it and the error shows up clearly in the UI.

#It is better than `if response.status_code != 200: print("error")` because that only prints a message. The task keeps going, "succeeds", and returns
#whatever it has (probably an error body or nothing). Prefect shows it as Completed, no retries happen, and downstream tasks run on bad data: they might
# crash confusingly, or worse, load garbage or an empty list.

#If the API returns a 500 error:
#- With raise_for_status(): extract fails, retries 2 times, then the flow stops. Nothing downstream runs, so no bad data gets loaded.
#- With the print version: the pipeline continues with an empty or malformed response. That can lead to corrupted downstream data,
#misleading results, or a pipeline that looks successful even though the data is wrong.

#Q2)
#Upsert means "insert the row, or update it if a row with the same key (date) already exists". When I fix the bug and re-run from the beginning,
#load_raw writes the same 365 dates again and simply overwrites them with identical values. No duplicates, no errors, and the end state is the same as
# if the pipeline had run once successfully. That is idempotency.

#With plain insert, the re run would hit rows whose dates already exist. Since date is a unique key, the database would reject them with a
#duplicate key error and load_raw would fail, so the pipeline could not get to the transform step I just fixed. (And if there were no unique constraint,
#I would silently end up with duplicate rows and wrong counts.)

#Q3)
@task
def log_enrichment_upsert(enrichment_records: list):
    logger = get_run_logger()
    logger.info(f"Upserted {len(enrichment_records)} enrichment records")

#Q4)
#The incremental check looks at weather_enriched and finds which dates are already there, then skips them. So each run only processes dates that are
#new. This helps with idempotency because running the pipeline once or ten times gives the same result in the database, and if the pipeline crashes
# halfway, a re-run picks up where it left off instead of starting over.

#If I removed the check and ran the ML and LLM steps on all 365 records every time:
#- Cost: I would pay for 365 OpenAI API calls on every run, even though I already have those answers.
#- Time: the pipeline would be much slower, because calling the LLM for 365 records takes minutes. A daily schedule would waste that time every day.
#- Data correctness: the LLM can give a different sentence each time, so my old recommendations would be overwritten with new text, and enriched_at
#would change for old rows. If the API failed partway, good rows could also be overwritten with the fallback text "Recommendation unavailable."