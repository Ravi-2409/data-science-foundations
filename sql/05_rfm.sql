-- 05_rfm.sql
-- Classic rule-based RFM scoring with NTILE(5) quintiles, as of the day before the
-- experiment. Compare with the k-means segmentation in src/shopstats/ml.py:
-- rules are transparent and stable; clustering finds data-driven groups.

WITH base AS (
    SELECT o.user_id,
           DATE_DIFF('day', MAX(o.order_ts), MAX(p.start_date)) AS recency_days,
           COUNT(DISTINCT o.order_id) AS frequency,
           SUM(o.order_value) AS monetary
    FROM stg_orders o
    CROSS JOIN exp_params p
    WHERE o.order_ts < p.start_date
      AND o.order_value IS NOT NULL
    GROUP BY o.user_id
), scored AS (
    SELECT *,
           NTILE(5) OVER (ORDER BY recency_days DESC) AS r_score,  -- recent = 5
           NTILE(5) OVER (ORDER BY frequency) AS f_score,
           NTILE(5) OVER (ORDER BY monetary) AS m_score
    FROM base
)
SELECT CASE
           WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Champions'
           WHEN r_score >= 3 AND f_score >= 3 THEN 'Loyal'
           WHEN r_score >= 4 THEN 'New or promising'
           WHEN r_score <= 2 AND m_score >= 4 THEN 'At risk big spenders'
           ELSE 'Hibernating'
       END AS rfm_segment,
       COUNT(*) AS customers,
       ROUND(AVG(recency_days), 1) AS avg_recency_days,
       ROUND(AVG(frequency), 2) AS avg_frequency,
       ROUND(AVG(monetary), 2) AS avg_monetary,
       ROUND(SUM(monetary) / SUM(SUM(monetary)) OVER (), 4) AS revenue_share
FROM scored
GROUP BY 1
ORDER BY avg_monetary DESC;
