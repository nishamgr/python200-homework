 --- Step 5: Verify with SQL --
-- Query 1: Row count and date range
SELECT 
    COUNT(*) AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM weather_raw;

-- Result:
-- total_rows: 365
-- earliest_date: 2023-01-01
-- latest_date: 2023-12-31

-- Query 2: Missing values
SELECT COUNT(*) AS rows_with_missing
FROM weather_raw
WHERE temperature_2m_max IS NULL
    OR temperature_2m_min IS NULL
    OR precipitation_sum IS NULL
    OR wind_speed_10m_max IS NULL;

-- Result:
-- rows_with_missing: 0


-- Yes, my SQL results matched my Python results because both use the same weather_raw table.
-- At first I had 366 rows instead of 365, and the latest date was 2026-11-09 instead of 2023-12-31. 
-- This was because of a test row I added in warmup_09.py. Using upsert in project_09.py did not remove it, 
-- because upsert only adds or updates rows. It does not delete them. After I deleted the test row, I had 365 rows, from 2023-01-01 to 2023-12-31.
-- I wrote rows to weather_raw in three places: the upsert in project_09.py, and insert_test_record() and safe_upsert() in warmup_09.py.