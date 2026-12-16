--Query 1: Raw tabloe summary

SELECT
  COUNT(*) AS total_rows,
  MAX(loaded_at) AS latest_loaded_at
FROM weather_raw;

--Result: 
-- total_rows | latest_loded_at
-- 365        | 2026-12-13 02:38:29.382478+00

--Query 2: Enriched table summary
SELECT
  COUNT(*) AS total_rows,
  MAX(enriched_at) AS latest_enriched_at,
  ROUND(
    100.0 * (SELECT COUNT(*) FROM weather_enriched WHERE good_for_running = true)
    / COUNT(*),
    1
  ) AS pct_good_for_running
FROM weather_enriched;

-- Result:
-- total_rows | latest_enriched_at             | pct_good_for_running
-- 365        | 2026-12-16 02:35:23.771036+00  |  86.6
  
-- Questions
--1: 1. Are the most recent loaded_at and enriched_at from the pipeline run you just finished? Why or why not?
-- The loaded_at timestamp is NOT from my latest run. DEFAULT now() only sets the time when a row is first inserted. My load_raw task uses upsert,
-- so on re-runs it updates rows that already exist and does not reset loaded_at. That is why loaded_at still shows the time of my original load. The enriched_at timestamp is from my most recent run that actually
-- processed data. In that run, transform skipped the dates that were already in weather_enriched and only processed the rows I had deleted, so only
-- those rows got a new enriched_at. In my later runs transform skipped all 365 dates, so nothing new was inserted and the timestamps did not change.

-- 2. Is the percentage of good running days what you expected for your city?
-- My result was 86.6%. I expected a high number because Oakland has mild weather and little rain for much of the year, so most days should be good for running.