# --- ML vs. LLM in Pipelines ---

#Q1)

#what each one produces?
#The ML classifier gives a simple answer: "good" or "skip".
#The LLM takes that answer and explains it in everyday language.

#why each one does it s job?
#The classifier learned from past examples already labeled "good" or "skip", so it is good at spotting those patterns in numbers. 
#It is fast, and the same input gives the same answer.
#The LLM learned from lots of text, so it is good at writing sentences that people can easily understand.

#what goes wrong if we swap them?
#If the LLM makes the decision-> it hasn't learned from our labeled examples, so it has to guess. 
#It might give different answers for the same input, and it is slower and costs more.
#If the ML model writes the recommendation-> it can't. It only knows how to pick a label like "good" or "skip", not how to write sentences.

# In general-> the classifier decides, and the LLM explains.

#Q2)
#Converting a date string like "2023-07-04" to day-of-week -> I would use deterministic code because day-of-week follows fixed calenndar rules, so a standard function gives the exact answer everytime. 
#Classifying a job posting as "entry-level", "mid-level", or "senior" based on freeform text -> Trained ML model because job postings are written in many different ways, so simple rules could miss things, and the model
#can learn from labeled examples which ones are entry-level, mid-level, or senior.
#Predicting customer churn given 15 numeric features and a labeled training dataset -> Trained Model because it has numeric features and loabled data, so the model can learn the patterns of 
#customers who left and predict who might leave next.
#Normalizing inconsistent city names ("NYC", "New York City", "New York, NY") to a canonical form ->  Deterministic code because we can make a dictionary that chnages "NYC", "New York City", "New York, NY" into "New York", and it gives the same
#answer everytime. -> Deterministic code because adding a column is simple math, and somethings like df["revenue"].sum() gives a reliable total everytime.

#Q3)
#Incremental processing means the script only processes new records and skips the ones already done.
#This is important because it saves time and money in the pipeline. If the script re-processed all 365 records every run, it would cost more, especially if each record uses a paid API or LLM call.
#For correctness, it could create duplicate rows if results are appended, or give different results for old records if an LLM is used.

# --- Prompt Design ---
#Q1) 
SYSTEM_PROMPT = (
    "You are writing a two-sentence running recommendation for a daily weather summary app. "
    "You will receive weather conditions for a single day and a machine learning prediction "
    "about whether the day is good for running. "
    "Write exactly two sentences. The first sentence states the prediction. "
    "The second sentence explains the reasoning using the weather conditions. "
    "Be direct, practical, and specific. "
    "Do not use bullet points, headers, or phrases like 'Based on the data'."
)

#To accommodate two sentences, I would change the validation logic to check for exactly two sentences insteaad of one.
#I would split the response on ending punctuation (. ! ?) followed by a space or the end of the text, and check that the count is 2.
#This avoids spitting decimals like 73.5 into seperate sentences.

#When to use call_with_retry in a production pipeline:
#I would use it when an API call fails for a short, temporary reason, like a timeout or too many requests. Waiting 2 seconds and trying again often works,
#so I don't lose the record. I would not retry for problems like a wrong API key, because it would fail every time. If all attempts fail, it returns None
#so the pipeline can keep going.

#Q2) 
import time
import os

import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()
client = OpenAI()
api_key = os.getenv("OPENAI_API_KEY")
RESOURCES_DIR = Path("resources")

def call_with_retry(client, messages, max_retries=3):
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=100,
            )
        except Exception as e:
            print(f"  Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2)        #2-second wait between attempts
    return None

messages = [{"role": "user", "content": "Say hello in one sentence."}]

response = call_with_retry(client, messages)

if response is None:
    print("All attempts failed.")
else:
    print(response.choices[0].message.content)