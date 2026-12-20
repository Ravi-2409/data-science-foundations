-- 06_data_quality_checks.sql
-- Assertions written as queries: each row is one check with the number of
-- violating records. 0 = pass. In production these run in the pipeline
-- (dbt tests, Great Expectations, Soda) BEFORE any experiment readout.

SELECT 'raw_orders_duplicate_order_id' AS check_name,
       (SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM raw_orders) AS violations,
       'warn' AS severity  -- expected (at-least-once), handled in stg_orders
UNION ALL
SELECT 'stg_orders_duplicate_order_id',
       (SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM stg_orders), 'error'
UNION ALL
SELECT 'orders_without_session',
       (SELECT COUNT(*) FROM stg_orders o
        WHERE NOT EXISTS (SELECT 1 FROM stg_sessions s WHERE s.session_id = o.session_id)),
       'error'
UNION ALL
SELECT 'users_in_both_variants',
       (SELECT COUNT(*) FROM (SELECT user_id FROM stg_assignments
                              GROUP BY user_id HAVING COUNT(DISTINCT variant) > 1)),
       'error'
UNION ALL
SELECT 'assignment_outside_window',
       (SELECT COUNT(*) FROM stg_assignments a, exp_params p
        WHERE a.assigned_at < p.start_date
           OR a.assigned_at >= p.end_date + INTERVAL 1 DAY),
       'error'
UNION ALL
SELECT 'purchase_event_without_order',
       (SELECT COUNT(*) FROM stg_events e
        WHERE e.event_name = 'purchase'
          AND NOT EXISTS (SELECT 1 FROM stg_orders o WHERE o.session_id = e.session_id)),
       'error'
UNION ALL
SELECT 'order_value_null',
       (SELECT COUNT(*) FROM stg_orders WHERE order_value IS NULL), 'warn'
UNION ALL
SELECT 'negative_order_value',
       (SELECT COUNT(*) FROM stg_orders WHERE order_value < 0), 'error'
UNION ALL
SELECT 'session_device_unknown',
       (SELECT COUNT(*) FROM stg_sessions WHERE device = 'unknown'), 'warn';
