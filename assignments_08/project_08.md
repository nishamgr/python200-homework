# --- Step 5: Confirm ---
-> My Supabase project `python200` is set up: the `weather_raw` and `weather_enriched` tables exist with the correct columns, RLS is disabled on both, and my project URL and API key are stored in a `.env` file that is ignored by Git.


# --- Part B: Cloud Cost Analysis ---

Scenario A uses a small t3.micro instance for 160 hours a month. It costs $1.66 per month.

Scenario B uses a p3.2xlarge GPU instance running 24/7, a db.m5.large database, and 1 TB of S3 storage. It costs $2,417.04 per month ($2,233.80 for EC2, $159.69 for RDS, and $23.55 for S3).

I was surprised by how expensive Scenario B is, about $29,000 a year, and most of that is from the GPU instance. I was also surprised that storing 1 TB of data is so cheap, only $23.55 a month compared to $2,233.80 a month for the GPU instance.

Scenario B costs about 1,450 times more per month than Scenario A. To me, this shows that a GPU is only worth it when  you really need it, like for training deep learning models. For simple tasks, a smaller instance is enough. It's also a good idea to turn the GPU instance off when you're not using it. 

# --- Project_08 Video ---
[watch my project 8 walkthrough](https://youtu.be/hU-LLW3Z4sQ)
