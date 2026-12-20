-- 04_experiment_user_metrics.sql
-- The governed, user-level experiment metric table (one row per assigned user).
-- This is the SQL twin of src/shopstats/metrics.py::experiment_user_table;
-- tests/test_sql.py asserts that both produce identical numbers.
-- LEFT JOIN from assignments is essential: non-buyers must stay in the denominator.

WITH post_orders AS (
    SELECT a.user_id,
           COUNT(DISTINCT o.order_id) AS orders,
           COALESCE(SUM(o.order_value), 0) AS revenue,
           COUNT(o.order_value) AS valued_orders,
           SUM(CASE WHEN o.is_returned THEN 1 ELSE 0 END) AS returned_orders
    FROM stg_assignments a
    JOIN stg_orders o
      ON o.user_id = a.user_id
     AND o.order_ts >= a.assigned_at
    CROSS JOIN exp_params p
    WHERE o.order_ts < p.end_date + INTERVAL 1 DAY
    GROUP BY a.user_id
), pre_orders AS (
    SELECT o.user_id,
           COUNT(DISTINCT o.order_id) AS pre_orders,
           COALESCE(SUM(o.order_value), 0) AS pre_revenue
    FROM stg_orders o
    CROSS JOIN exp_params p
    WHERE o.order_ts >= p.start_date - INTERVAL (p.pre_period_days) DAY
      AND o.order_ts < p.start_date
    GROUP BY o.user_id
)
SELECT a.user_id,
       a.variant,
       a.assigned_at,
       COALESCE(po.orders, 0) AS orders,
       COALESCE(po.revenue, 0) AS revenue,
       COALESCE(po.valued_orders, 0) AS valued_orders,
       COALESCE(po.returned_orders, 0) AS returned_orders,
       COALESCE(pr.pre_orders, 0) AS pre_orders,
       COALESCE(pr.pre_revenue, 0) AS pre_revenue,
       CASE WHEN COALESCE(po.orders, 0) > 0 THEN 1 ELSE 0 END AS converted
FROM stg_assignments a
LEFT JOIN post_orders po USING (user_id)
LEFT JOIN pre_orders pr USING (user_id)
ORDER BY a.user_id;
