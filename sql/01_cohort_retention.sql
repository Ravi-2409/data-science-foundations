-- 01_cohort_retention.sql
-- Weekly retention by monthly signup cohort.
-- "Retained in week k" = had at least one session in days [7k, 7k+7) after signup.
-- Only weeks that every member of the cohort has fully lived through are shown,
-- otherwise late signups would make recent weeks look artificially bad
-- (right-censoring).

WITH cohort AS (
    SELECT user_id,
           signup_date,
           DATE_TRUNC('month', signup_date) AS cohort_month
    FROM stg_users
), activity AS (
    SELECT DISTINCT s.user_id,
           CAST(FLOOR(DATE_DIFF('day', c.signup_date, CAST(s.session_start AS DATE)) / 7)
                AS INTEGER) AS week_number
    FROM stg_sessions s
    JOIN cohort c USING (user_id)
), cohort_size AS (
    SELECT cohort_month,
           COUNT(*) AS cohort_users,
           MAX(signup_date) AS last_signup
    FROM cohort
    GROUP BY cohort_month
), retained AS (
    SELECT c.cohort_month, a.week_number, COUNT(DISTINCT a.user_id) AS active_users
    FROM activity a
    JOIN cohort c USING (user_id)
    GROUP BY 1, 2
)
SELECT strftime(r.cohort_month, '%Y-%m') AS cohort,
       cs.cohort_users,
       r.week_number,
       r.active_users,
       ROUND(r.active_users / cs.cohort_users, 4) AS retention_rate
FROM retained r
JOIN cohort_size cs USING (cohort_month)
CROSS JOIN exp_params p
WHERE r.week_number <= 12
  -- right-censoring guard: the cohort's last signup must have completed the week
  AND cs.last_signup + INTERVAL ((r.week_number + 1) * 7) DAY <= p.end_date + INTERVAL 1 DAY
ORDER BY cohort, week_number;
