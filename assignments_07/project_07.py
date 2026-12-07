import matplotlib
matplotlib.use("Agg")   # must come before pyplot is imported anywhere

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from scipy.stats import pearsonr
from smolagents import CodeAgent, OpenAIServerModel, tool

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "resources" / "happiness_project"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

df = None   #shared global DataFrame, filled in by load_happiness_data

COLUMN_NAMES = {
    "Country": "country",
    "Regional indicator": "region",
    "Happiness score": "happiness_score",
    "Ladder score": "happiness_score",   # the 2024 file uses this name
    "GDP per capita": "gdp_per_capita",
}

#tool1
@tool
def load_happiness_data() -> dict:
    """Load the World Happiness dataset (2015-2024) into memory.

    Reads every yearly CSV file in the happiness_project folder, renames the
    columns to simple names, adds a year column, and merges everything into
    one table. Call this first, before any other tool. The columns include
    country, region, happiness_score, gdp_per_capita, and year.

    Returns:
        A dict with "shape" (rows, columns) and "columns" (list of column names).
    """
    global df

    frames = []
    for path in sorted(DATA_DIR.glob("world_happiness_*.csv")):
        year_df = pd.read_csv(path, sep=";", decimal=",")
        year_df = year_df.rename(columns=COLUMN_NAMES)
        year_df["year"] = int(path.stem.split("_")[-1])   #"world_happiness_2020" -> 2020
        frames.append(year_df)

    if not frames:
        return {"error": f"No world_happiness_*.csv files found in {DATA_DIR}."}

    df = pd.concat(frames, ignore_index=True)
    
    return {"shape": df.shape, "columns": df.columns.tolist()}

#tool2
@tool
def summarize_column(column: str) -> dict:
    """Return descriptive statistics for a single column in the loaded dataset.

    Gives count, mean, std, min, max, and percentiles for numeric columns, or
    count, unique, top, and freq for text columns. The data must be loaded first
    with load_happiness_data.

    Args:
        column: The name of the column to summarize, e.g. "happiness_score".

    Returns:
        A dict of descriptive statistics, or {"error": "..."} if no data is
        loaded or the column is not found.
    """
    if df is None:
        return {"error": "No data is loaded. Call load_happiness_data first."}
    if column not in df.columns:
        return {"error": f"'{column}' is not a column. Options: {df.columns.tolist()}"}
    return df[column].describe().to_dict()

#tool3
@tool
def compute_correlation(col1: str, col2: str) -> dict:
    """Compute the Pearson correlation coefficient and p-value between two numeric columns.

    Use this to measure the strength and direction of the linear relationship
    between two columns. A small p-value (for example below 0.05) means the
    relationship is statistically significant. The data must be loaded first
    with load_happiness_data.

    Args:
        col1: Name of the first numeric column, e.g. "gdp_per_capita".
        col2: Name of the second numeric column, e.g. "happiness_score".

    Returns:
        A dict with "col1", "col2", "pearson_r", and "p_value" (each rounded to
        4 decimal places), or {"error": "..."} if no data is loaded, a column is
        not found, or the correlation cannot be computed.
    """
    if df is None:
        return {"error": "No data is loaded. Call load_happiness_data first."}
    for col in (col1, col2):
        if col not in df.columns:
            return {"error": f"'{col}' is not a column. Options: {df.columns.tolist()}"}

    data = df[[col1, col2]].dropna()
    if len(data) < 2:
        return {"error": "Not enough non-missing rows to compute a correlation."}

    try:
        r, p = pearsonr(data[col1], data[col2])
    except Exception as e:
        return {"error": f"Could not compute correlation (are both columns numeric?): {e}"}

    return {
        "col1": col1,
        "col2": col2,
        "pearson_r": round(float(r), 4),
        "p_value": round(float(p), 4),
    }

#tool4
@tool
def get_top_n_countries(column: str, year: int, n: int = 5) -> dict:
    """Return the top N countries ranked by a given column for a specific year.

    Filters the dataset to one year, sorts by the chosen column from highest to
    lowest, and returns the first N rows. The data must be loaded first with
    load_happiness_data.

    Args:
        column: The column to rank by, e.g. "happiness_score".
        year: The year to look at, between 2015 and 2024, e.g. 2020.
        n: How many countries to return. Defaults to 5.

    Returns:
        A dict with "top_countries", a list of dicts that each have "country"
        and the requested column value, or {"error": "..."} if no data is
        loaded, the column is not found, or there is no data for that year.
    """
    if df is None:
        return {"error": "No data is loaded. Call load_happiness_data first."}
    if column not in df.columns:
        return {"error": f"'{column}' is not a column. Options: {df.columns.tolist()}"}

    year_df = df[df["year"] == year]
    if year_df.empty:
        return {"error": f"No data for year {year}. Available years: {sorted(df['year'].unique().tolist())}"}

    top = year_df.sort_values(column, ascending=False).head(n)
    return {"top_countries": top[["country", column]].to_dict(orient="records")}

#result = load_happiness_data()
#print(result)
#print(df.dtypes)
#print(df["year"].value_counts().sort_index())
#print(df[["happiness_score", "gdp_per_capita"]].isna().sum())

# --- Task 2: Build the AI Agent ---

from smolagents import CodeAgent, OpenAIServerModel

model = OpenAIServerModel(api_key=api_key, model_id="gpt-4o-mini")

SYSTEM_PROMPT = """
You are a data analyst assistant for the World Happiness dataset.
Use the available tools for loading data, summarizing columns, computing correlations,
and ranking countries. Write Python code directly only when the tools are not sufficient
(for example, when creating custom plots or computing something the tools don't cover).
load_happiness_data() returns only a summary dict (shape and columns), never the data.
Never assign the result of load_happiness_data() to df. Call it without assigning.
The DataFrame `df` already exists and has columns country, region, happiness_score,
gdp_per_capita, year. Always start from the full `df`. For filtered copies, use a new
variable (e.g. df_2020 = df[df['year'] == 2020]) and never reuse variables from earlier steps.
Never invent or mock data. If something is missing, say so.
When plotting, save the figure with plt.savefig('outputs/<name>.png') and plt.close();
never call plt.show().
Always reply with "Thought: ..." then a <code> block, and finish with final_answer(...).
Be concise and student-friendly in your responses.
"""

agent = CodeAgent(
    tools=[load_happiness_data, summarize_column, compute_correlation, get_top_n_countries],
    model=model,
    instructions=SYSTEM_PROMPT,
    additional_authorized_imports=["pandas", "matplotlib.pyplot", "scipy.stats"],
    max_steps=8,
)
print(agent.run("Load the happiness data and tell me how many rows and columns it has."))

# --- Task 3: Run Guided Queries ---
if __name__ == "__main__":
    #fills the global df so it's not None
    load_happiness_data()
    agent.python_executor.send_variables({"df": df}) #gives the agent's sandbox a copy
    
#5 QUESTIONS
queries = [
    "Load the happiness data and tell me its shape and column names.",
    "Summarize the happiness_score column.",
    "What is the correlation between gdp_per_capita and happiness_score? Is it statistically significant?",
    "Show me the top 5 happiest countries in 2020.",
    "Plot happiness_score over the years as a line chart, with one line per region. Save the plot to outputs/happiness_by_region.png.",
]

for query in queries:
    print(f"\n--- Query: {query} ---")
    response = agent.run(query, reset=False)
    print(response)
    
plot_path = OUTPUT_DIR / "outputs" / "happiness_by_region.png"
print("Plot saved:" if plot_path.exists() else "Plot Not Found:", plot_path)

# --- Task 4: Your Own Questions ---

# My query 1
my_query_1 = "which country had the highest gdp_per_capita in 2019?"   # replace with your question
response_1 = agent.run(my_query_1, reset=False)
print(response_1)
# Comment: Tool use only. The agent called get_top_n_countries(column="gdp_per_capita") and returned Qatar. No custom code was implemented.
#

# My query 2
my_query_2 = "Which region had the biggest increase in average happiness_score from 2020 t0 2024?"   # replace with your question
response_2 = agent.run(my_query_2, reset=False)
print(response_2)
# Comment: Code generation only. No tool groups by region and compares years, so the agent wrote own pandas
#code. Result was East Asia had the biggest increase (+0.22) 

pivot = df.groupby(["region", "year"])["happiness_score"].mean().unstack()
print((pivot[2024] - pivot[2020]).sort_values(ascending=False))

# --- Task 5: Reflection ---

# --- Reflection ---
#
# 1. In Query 3, the agent called the compute_correlation tool and got a Pearson r of 0.6313 and a p_value of 0.0.
#    Then it reported {'correlation': 0.6313, 'p_value': 0.0, 'statistically_significant': True}.
#    An r of 0.63 means a moderately strong positive relationship: countries with a higher gdp_per_capita tend to have a higher
#    happiness_score. The p-value rounds to 0.0, which is far below 0.05, so it's significant. The agent
#    answered both parts of the question correctly, but its answer was just a dictionary of numbers.
#    It did not explain the result in words (like "moderate positive") or say what the p-value means, so the answer was correct but not very easy to understand.
# 2. Yes. When I asked which region had the biggest increase in happiness_score from 2020 to 2024,
#    my first runs went badly. Part of that was my own setup, because my prompt was mixed up and the agent's session kept old variables. When the agent got stuck, instead of saying it could
#    not find the region data, it made up a region_mapping with only three countries and reported Europe as the answer. It sounded confident even when it was wrong. After I corrected my prompt
#    and ran it again, it wrote its own pandas code and correctly found East Asia (+0.22). 
# 3. Probably, I would add a tool that gives the average of a column for each region in a certain year. I would call it get_average_by_region(column, year). For example,
#    get_average_by_region("happiness_score", 2022) would show the average happiness score for every region in 2022.
#    I think this would help because right now none of my tools know about regions. The get_top_n_countries tool only gives the country name and one number. When I
#    asked a question about regions, the agent had to write its own code, and one time it even made up fake data. If there was a tool for this, the agent could just
#    call it and get the real answer, like it did when it used get_top_n_countries. 


