-- 02_checkout_funnel.sql
-- Session funnel by experiment variant, counted from the user's assignment time.
-- Step conversion = sessions reaching step / sessions reaching the previous step.
-- Expectation: the one-page checkout changes ONLY begin_checkout -> purchase.

WITH exposed_sessions AS (
    SELECT s.session_id, a.variant
    FROM stg_sessions s
    JOIN stg_assignments a USING (user_id)
    CROSS JOIN exp_params p
    WHERE s.session_start >= a.assigned_at
      AND s.session_start < p.end_date + INTERVAL 1 DAY
), steps AS (
    SELECT es.variant,
           es.session_id,
           MAX(CASE WHEN e.event_name = 'view_product' THEN 1 ELSE 0 END) AS viewed,
           MAX(CASE WHEN e.event_name = 'add_to_cart' THEN 1 ELSE 0 END) AS carted,
           MAX(CASE WHEN e.event_name = 'begin_checkout' THEN 1 ELSE 0 END) AS checkout,
           MAX(CASE WHEN e.event_name = 'purchase' THEN 1 ELSE 0 END) AS purchased
    FROM exposed_sessions es
    JOIN stg_events e USING (session_id)
    GROUP BY 1, 2
), agg AS (
    SELECT variant,
           COUNT(*) AS sessions,
           SUM(viewed) AS view_product,
           SUM(carted) AS add_to_cart,
           SUM(checkout) AS begin_checkout,
           SUM(purchased) AS purchase
    FROM steps
    GROUP BY variant
)
SELECT variant,
       sessions,
       view_product,
       add_to_cart,
       begin_checkout,
       purchase,
       ROUND(view_product / sessions, 4) AS pct_view,
       ROUND(add_to_cart / view_product, 4) AS pct_cart_given_view,
       ROUND(begin_checkout / add_to_cart, 4) AS pct_checkout_given_cart,
       ROUND(purchase / begin_checkout, 4) AS pct_purchase_given_checkout,
       ROUND(purchase / sessions, 4) AS session_conversion
FROM agg
ORDER BY variant;
