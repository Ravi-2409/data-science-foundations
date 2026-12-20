-- 03_percentiles.sql
-- Percentiles describe skewed data far better than averages.
-- quantile_cont interpolates (like pandas' default); quantile_disc returns an actual
-- value from the data; approx_quantile uses a sketch (t-digest) and scales to
-- billions of rows - the version you would use on a warehouse-sized table.

SELECT 'order_value_by_device' AS metric,
       s.device AS grp,
       COUNT(*) AS n,
       ROUND(AVG(o.order_value), 2) AS mean,
       ROUND(quantile_cont(o.order_value, 0.50), 2) AS p50,
       ROUND(quantile_cont(o.order_value, 0.90), 2) AS p90,
       ROUND(quantile_cont(o.order_value, 0.99), 2) AS p99,
       ROUND(approx_quantile(o.order_value, 0.99), 2) AS p99_approx
FROM stg_orders o
JOIN stg_sessions s USING (session_id)
WHERE o.order_value IS NOT NULL
GROUP BY s.device

UNION ALL

SELECT 'page_load_ms_by_variant' AS metric,
       a.variant AS grp,
       COUNT(*) AS n,
       ROUND(AVG(s.page_load_ms), 2) AS mean,
       quantile_cont(s.page_load_ms, 0.50) AS p50,
       quantile_cont(s.page_load_ms, 0.90) AS p90,
       quantile_cont(s.page_load_ms, 0.99) AS p99,
       approx_quantile(s.page_load_ms, 0.99) AS p99_approx
FROM stg_sessions s
JOIN stg_assignments a USING (user_id)
CROSS JOIN exp_params p
WHERE s.session_start >= a.assigned_at
  AND s.session_start < p.end_date + INTERVAL 1 DAY
GROUP BY a.variant
ORDER BY metric, grp;
