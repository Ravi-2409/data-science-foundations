-- 00_staging.sql
-- Silver layer: cleaned, de-duplicated views on top of the raw (bronze) tables.
-- Mirrors src/shopstats/cleaning.py so SQL users and Python users see the same data.
-- Raw tables (raw_users, raw_sessions, raw_events, raw_orders, raw_assignments) and
-- the one-row table exp_params are created by src/shopstats/sql_analytics.py.

-- Bots: users whose session count is beyond a far-out Tukey fence on the log scale.
CREATE OR REPLACE VIEW stg_bots AS
WITH counts AS (
    SELECT user_id, COUNT(*) AS n_sessions, LN(COUNT(*)) AS log_n
    FROM raw_sessions
    GROUP BY user_id
), fence AS (
    SELECT quantile_cont(log_n, 0.75)
           + 3 * (quantile_cont(log_n, 0.75) - quantile_cont(log_n, 0.25)) AS hi
    FROM counts
)
SELECT c.user_id, c.n_sessions
FROM counts c, fence f
WHERE c.log_n > f.hi;

CREATE OR REPLACE VIEW stg_users AS
SELECT *
FROM raw_users
WHERE user_id NOT IN (SELECT user_id FROM stg_bots);

CREATE OR REPLACE VIEW stg_sessions AS
SELECT session_id, user_id, session_start,
       COALESCE(device, 'unknown') AS device,
       pages_viewed, page_load_ms
FROM raw_sessions
WHERE user_id NOT IN (SELECT user_id FROM stg_bots);

CREATE OR REPLACE VIEW stg_events AS
SELECT *
FROM raw_events
WHERE user_id NOT IN (SELECT user_id FROM stg_bots);

-- At-least-once delivery produced duplicate order rows: keep one per order_id.
CREATE OR REPLACE VIEW stg_orders AS
SELECT *, coupon_code IS NOT NULL AS has_coupon
FROM raw_orders
WHERE user_id NOT IN (SELECT user_id FROM stg_bots)
QUALIFY ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY order_ts) = 1;

CREATE OR REPLACE VIEW stg_assignments AS
SELECT *
FROM raw_assignments
WHERE user_id NOT IN (SELECT user_id FROM stg_bots);
