# 10 - SQL for Analytics: Cohorts, Funnels, Percentiles and Metric Tables

> Queries: `sql/00_staging.sql` .. `sql/06_data_quality_checks.sql`.
> Runner: `src/shopstats/sql_analytics.py`, `scripts/run_sql.py`.
> Notebook: `notebooks/07_sql_analytics.ipynb`. Tests: `tests/test_sql.py`.

Analytics SQL is where data engineering and data science meet. Every query here
runs on **DuckDB**, an in-process columnar OLAP engine: no server, reads CSV and
Parquet directly, and its SQL dialect is close to Snowflake/BigQuery/Postgres.

```
make data && python scripts/run_sql.py checkout_funnel
python scripts/run_sql.py all
```

## 1. Layering: raw -> staging -> analysis

```
raw_users raw_sessions raw_events raw_orders raw_assignments   (bronze, as landed)
     \          |           |          |            /
      +-------- sql/00_staging.sql (views) --------+
      | stg_bots      users beyond a log-IQR fence  |
      | stg_orders    dedup with QUALIFY             |
      | stg_sessions  NULL device -> 'unknown'       |
      +--------------------+-------------------------+
                           |
   01 cohorts  02 funnel  03 percentiles  04 metrics  05 rfm  06 DQ
```

`sql_analytics.connect()` loads the raw files with explicit types for columns
the sniffer could misread (`_TYPES`), creates an `exp_params` table (dates from
`ExperimentConfig` - one source of truth for both Python and SQL), and runs the
staging script.

### Deduplication with QUALIFY

```sql
SELECT *
FROM raw_orders
QUALIFY ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY order_ts) = 1;
```

`QUALIFY` filters on a window function without a subquery (DuckDB, Snowflake,
BigQuery, Databricks). In Postgres, wrap it in a CTE and filter `rn = 1`.

### Outlier fence in SQL

```sql
WITH counts AS (
    SELECT user_id, LN(COUNT(*)) AS log_n FROM raw_sessions GROUP BY user_id
), fence AS (
    SELECT quantile_cont(log_n, 0.75)
           + 3 * (quantile_cont(log_n, 0.75) - quantile_cont(log_n, 0.25)) AS hi
    FROM counts
)
SELECT c.user_id FROM counts c, fence f WHERE c.log_n > f.hi;
```

Same rule as `cleaning.flag_bots`; a test checks both find the same bots.

## 2. Cohort retention (`01_cohort_retention.sql`)

A **cohort** groups users by a shared start event (signup month). Retention in
week k = share of the cohort active in days [7k, 7k + 7) after their own
signup. Aligning on each user's **own** start date (not calendar weeks) is the
key idea.

```
cohort   wk0   wk1   wk2   wk3   wk4  ...  wk12
2026-01  0.69  0.57  0.50  0.45  0.43       0.33
2026-03  0.68  0.56  0.48  0.45  0.41       0.33
2026-06  0.68  0.55  0.49  0.43   --
```

How to read the triangle:

- **Rows** (a cohort over time): the retention curve - steep early drop, then
  a plateau of ~33% (the "smile" or flattening that signals product-market
  fit; a curve going to zero is a leaky bucket).
- **Columns** (same age, different cohorts): is the product getting better at
  retaining new users? Here cohorts are similar; later cohorts include more
  social-ad signups (a deliberate **mix shift** in the generator), which drags
  slightly on early weeks. Always check acquisition mix before crediting or
  blaming the product.
- **Right-censoring**: the June cohort has not lived 5 weeks yet. The query
  only reports week k for a cohort if its **last** signup completed week k
  before the data end:

```sql
AND cs.last_signup + INTERVAL ((r.week_number + 1) * 7) DAY
    <= p.end_date + INTERVAL 1 DAY
```

Without that guard, partially observed weeks look like collapsing retention -
a very common dashboard bug.

Variants worth knowing: **N-day retention** (active exactly on day N),
**unbounded/rolling** retention (active on day N or later), revenue retention
(net dollar retention), and survival curves (time to churn).

## 3. Funnels (`02_checkout_funnel.sql`)

A funnel counts units reaching each ordered step. Implementation pattern:
one row per session with a 0/1 flag per step via conditional aggregation:

```sql
MAX(CASE WHEN e.event_name = 'add_to_cart' THEN 1 ELSE 0 END) AS carted
```

then step rates relative to the previous step:

```
variant    sessions  view   cart   checkout  purchase  p(buy|checkout)
control      45,601  37,313  9,718   6,045     3,037      0.502
treatment    46,588  38,058 10,154   6,337     3,517      0.555
```

Upstream steps barely differ; the `checkout -> purchase` step jumps by ~10%
relative - exactly where the one-page checkout acts. The funnel shows **where**;
the A/B test (at the user level) shows **whether** with proper uncertainty.

Funnel design choices to state explicitly:

- **Unit**: session or user? (Here session; the experiment uses users.)
- **Strict order**: must steps happen in sequence and within a time limit?
  (Strict funnels need window functions over ordered events, e.g.
  `LAG`/`MIN(ts) FILTER` per step, or `MATCH_RECOGNIZE` in Snowflake.)
- **Exposure filter**: only sessions after the user's assignment time.

## 4. Percentiles (`03_percentiles.sql`)

```sql
quantile_cont(order_value, 0.99)     -- interpolated (like pandas default)
quantile_disc(order_value, 0.99)     -- an actual value from the data
approx_quantile(order_value, 0.99)   -- t-digest sketch, scales to billions
```

```
metric                    grp        p50     p90     p99   p99_approx
order_value_by_device     desktop   92.10  238.57  537.41   541.00
page_load_ms_by_variant   control   1267    2079    3071     3070
page_load_ms_by_variant   treatment 1304    2141    3172     3177
```

Notes:

- Exact percentiles need a sort (or selection) over all rows - expensive and
  not mergeable across partitions. Sketches (t-digest, KLL, HDR histograms)
  are mergeable: compute per partition/day, combine later. This is why
  latency dashboards in Spark/BigQuery/Snowflake use `APPROX_PERCENTILE`.
- A percentile of percentiles is not a percentile: you cannot average daily
  p95s to get a weekly p95. Store sketches or raw histograms instead.
- Percentiles of sessions pool heavy users' sessions; for experiment
  inference resample users (doc 05).

## 5. The experiment metric table (`04_experiment_user_metrics.sql`)

The most important query in the repo. Patterns to notice:

- **Start from the randomization table** (`stg_assignments`) and LEFT JOIN
  outcomes, so non-buyers stay with zeros:

```sql
FROM stg_assignments a
LEFT JOIN post_orders po USING (user_id)
...
CASE WHEN COALESCE(po.orders, 0) > 0 THEN 1 ELSE 0 END AS converted
```

- **Exposure-aware windows**: outcomes count only from `assigned_at` to the end
  date; the pre-period CUPED covariate uses a window **before** the start.
- **NULL semantics**: `SUM(order_value)` ignores NULLs; `COUNT(order_value)`
  counts non-null values (valued orders, the AOV denominator);
  `COUNT(DISTINCT order_id)` counts orders.
- Parity with Python is tested user by user.

From this table, a stats engine needs only per-arm aggregates:

```sql
SELECT variant,
       COUNT(*)                 AS n,
       AVG(converted)           AS conversion,
       AVG(revenue)             AS mean_rev,
       VAR_SAMP(revenue)        AS var_rev,
       COVAR_SAMP(revenue, pre_revenue) AS cov_rev_pre,  -- CUPED theta numerator
       VAR_SAMP(pre_revenue)    AS var_pre               -- CUPED theta denominator
FROM user_metrics          -- the result of sql/04, saved as a table
GROUP BY variant;
```

## 6. RFM with window functions (`05_rfm.sql`)

`NTILE(5) OVER (ORDER BY monetary)` assigns quintile scores; CASE rules map
score combinations to segments; `SUM(SUM(monetary)) OVER ()` computes the grand
total for revenue shares in the same query (a window over an aggregate). Rule
segments are transparent and stable; compare with k-means in doc 08.

## 7. Data-quality checks as SQL (`06_data_quality_checks.sql`)

Each check is a scalar subquery returning a violation count, unioned into one
result with a severity. Pipelines can fail on `severity = 'error' AND
violations > 0` - the same idea as dbt tests. `tests/test_sql.py` asserts all
error checks are zero.

## 8. Window functions cheat sheet

| Function | Use |
|---|---|
| ROW_NUMBER() | dedup, latest record per key |
| RANK / DENSE_RANK | leaderboards with ties |
| LAG / LEAD | previous/next event, time between orders |
| SUM() OVER (ORDER BY ...) | running totals |
| AVG() OVER (ROWS 6 PRECEDING) | 7-day moving average |
| NTILE(n) | quantile buckets |
| FIRST_VALUE / LAST_VALUE | first touch / last touch |

Example - days between consecutive orders per user:

```sql
SELECT user_id, order_ts,
       DATE_DIFF('day',
                 LAG(order_ts) OVER (PARTITION BY user_id ORDER BY order_ts),
                 order_ts) AS days_since_prev
FROM stg_orders;
```

## 9. Analytics SQL pitfalls

- **Fan-out joins**: joining orders to events multiplies rows; aggregate to
  the target grain **before** joining, or count DISTINCT keys.
- **Wrong denominator**: INNER JOIN from orders silently drops non-buyers.
- **Integer division**: `purchases / sessions` truncates in some engines
  (Postgres, SQL Server); cast to DECIMAL/DOUBLE. (DuckDB's `/` returns a
  double.)
- **NULLs**: `col <> 'x'` excludes NULL rows; `NOT IN (subquery with NULL)`
  returns nothing - prefer `NOT EXISTS`.
- **Time zones**: compute "day" in the business time zone, consistently.
- **Late-arriving data**: a funnel computed at 01:00 misses events still in
  flight; define a watermark and freshness SLA.
- **Averages of ratios** vs ratios of sums (doc 06).

## Check yourself

1. Why do cohort tables align users on their own signup date?
2. What is right-censoring in retention, and how does the query avoid it?
3. Why does `04_experiment_user_metrics.sql` start from assignments with a LEFT
   JOIN?
4. Can you compute weekly p95 latency from seven daily p95 values?
5. What does `QUALIFY` do, and how would you write it without QUALIFY?
6. A join of orders to events doubles revenue. What happened?
7. Which aggregates must the SQL layer provide for a CUPED-adjusted t-test?

**Answers**

1. So that "week k" means the same age for every user; calendar alignment
   mixes users at different life stages.
2. Recent cohorts have not been observed for all weeks; reporting those weeks
   understates retention. The query reports week k only if the cohort's last
   signup completed it before the data end.
3. Non-buyers must be in the denominator with zero outcomes; an inner join from
   orders would compute conversion among buyers (100%).
4. No; percentiles do not aggregate. Use raw data, histograms or mergeable
   sketches (t-digest).
5. Filters rows by a window function result; without it: compute ROW_NUMBER()
   in a CTE, then `WHERE rn = 1`.
6. Fan-out: each order matched several events; aggregate events to order grain
   first or join on a unique key.
7. Per arm: n, mean and variance of Y, mean and variance of X, and cov(Y, X)
   (pooled theta can be derived from the per-arm sums).
