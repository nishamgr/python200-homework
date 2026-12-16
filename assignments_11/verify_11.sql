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
--1: 
