---1 dates  in weather_raw with no mathcing row in weather_enriched
SELECT r.date
FROM weather_raw AS r
LEFT JOIN weather_enriched AS e
    ON r.date = e.date
WHERE e.date IS NULL
ORDER BY r.date;
--Before transform_10.py:
--Rows returned: 365
--First date: 2023-01-01
--Last date: 2023-12-31

--After transform_10.py
--Rows returned: 0
--First date: n/a
--Last date: n/a

--2: Good vs. not good days for running
SELECT good_for_running, COUNT(*) AS num_days
FROM weather_enriched
GROUP BY good_for_running;

-- good_for_running |  num_days
-- false            |  50
-- true             |  315

--Reflection 
-- Query1 change between runs: Before the transform it returned all 365 dates because weather_enriched was empty. After the transform it returned 0 rows,
-- so every raw date was enriched. This shows the incremental read in Step 1
-- works: it only picks dates missing from weather_enriched, and a rerun found nothing left to process ("To process: 0").
-- Query 2 vs. Python count from Step 5: Yes, they match. Query 2 shows 315 good days, and the Python verify step printed "Days good for running: 315".