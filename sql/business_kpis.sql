-- =============================================================================
-- Business Intelligence & Retail KPI SQL Queries (DuckDB Dialect)
-- Tables available:
--   clean_sales     : validated positive sales transactions
--   returns         : isolated customer return/refund transactions
--   product_catalog : master SKU pricing, cost, lead_time_days, current_stock
-- =============================================================================

-- @name: executive_summary
WITH sales_agg AS (
    SELECT
        COUNT(DISTINCT order_id) AS total_orders,
        SUM(quantity) AS total_units_sold,
        ROUND(SUM(gross_revenue), 2) AS total_revenue,
        ROUND(SUM(cogs), 2) AS total_cogs,
        ROUND(SUM(gross_profit), 2) AS total_profit,
        ROUND(SUM(gross_profit) * 100.0 / NULLIF(SUM(gross_revenue), 0), 2) AS gross_margin_pct,
        ROUND(SUM(gross_revenue) / NULLIF(COUNT(DISTINCT order_id), 0), 2) AS avg_order_value
    FROM clean_sales
),
returns_agg AS (
    SELECT
        COUNT(*) AS return_transactions,
        COALESCE(SUM(ABS(quantity)), 0) AS returned_units,
        ROUND(COALESCE(SUM(refund_amount), 0), 2) AS total_refunds
    FROM returns
)
SELECT
    s.total_orders,
    s.total_units_sold,
    s.total_revenue,
    s.total_cogs,
    s.total_profit,
    s.gross_margin_pct,
    s.avg_order_value,
    r.return_transactions,
    r.returned_units,
    r.total_refunds,
    ROUND(r.returned_units * 100.0 / NULLIF(s.total_units_sold + r.returned_units, 0), 2) AS unit_return_rate_pct
FROM sales_agg s
CROSS JOIN returns_agg r;


-- @name: monthly_revenue_growth
WITH monthly AS (
    SELECT
        DATE_TRUNC('month', CAST(order_date AS DATE)) AS month_start,
        EXTRACT(YEAR FROM CAST(order_date AS DATE)) AS sales_year,
        COUNT(DISTINCT order_id) AS orders,
        SUM(quantity) AS units_sold,
        ROUND(SUM(gross_revenue), 2) AS revenue,
        ROUND(SUM(gross_profit), 2) AS profit
    FROM clean_sales
    GROUP BY 1, 2
)
SELECT
    month_start,
    orders,
    units_sold,
    revenue,
    profit,
    ROUND(
        (revenue - LAG(revenue) OVER (ORDER BY month_start)) * 100.0
        / NULLIF(LAG(revenue) OVER (ORDER BY month_start), 0),
        2
    ) AS mom_revenue_growth_pct,
    ROUND(
        SUM(revenue) OVER (
            PARTITION BY sales_year
            ORDER BY month_start
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ),
        2
    ) AS ytd_revenue
FROM monthly
ORDER BY month_start;


-- @name: channel_performance
WITH by_channel AS (
    SELECT
        channel,
        COUNT(DISTINCT order_id) AS orders,
        SUM(quantity) AS units_sold,
        ROUND(SUM(gross_revenue), 2) AS revenue,
        ROUND(SUM(gross_profit), 2) AS profit,
        ROUND(SUM(gross_profit) * 100.0 / NULLIF(SUM(gross_revenue), 0), 2) AS gross_margin_pct,
        ROUND(SUM(gross_revenue) / NULLIF(COUNT(DISTINCT order_id), 0), 2) AS avg_order_value
    FROM clean_sales
    GROUP BY channel
)
SELECT
    channel,
    orders,
    units_sold,
    revenue,
    profit,
    gross_margin_pct,
    avg_order_value,
    ROUND(revenue * 100.0 / NULLIF(SUM(revenue) OVER (), 0), 2) AS revenue_share_pct
FROM by_channel
ORDER BY revenue DESC;


-- @name: sku_abc_pareto
WITH date_span AS (
    SELECT
        DATEDIFF('day', MIN(CAST(order_date AS DATE)), MAX(CAST(order_date AS DATE))) + 1 AS total_days
    FROM clean_sales
),
sku_sales AS (
    SELECT
        s.sku,
        c.product_name,
        c.category,
        c.lead_time_days,
        c.current_stock,
        SUM(s.quantity) AS units_sold,
        ROUND(SUM(s.gross_revenue), 2) AS revenue,
        ROUND(SUM(s.gross_profit), 2) AS profit,
        ROUND(SUM(s.gross_profit) * 100.0 / NULLIF(SUM(s.gross_revenue), 0), 2) AS gross_margin_pct
    FROM clean_sales s
    JOIN product_catalog c ON s.sku = c.sku
    GROUP BY 1, 2, 3, 4, 5
),
ranked AS (
    SELECT
        ss.*,
        ROUND(ss.units_sold * 1.0 / NULLIF(d.total_days, 0), 2) AS avg_daily_units,
        ROUND(ss.revenue * 100.0 / NULLIF(SUM(ss.revenue) OVER (), 0), 2) AS revenue_share_pct,
        ROUND(
            SUM(ss.revenue) OVER (
                ORDER BY ss.revenue DESC
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) * 100.0 / NULLIF(SUM(ss.revenue) OVER (), 0),
            2
        ) AS cumulative_revenue_pct
    FROM sku_sales ss
    CROSS JOIN date_span d
)
SELECT
    sku,
    product_name,
    category,
    units_sold,
    avg_daily_units,
    revenue,
    profit,
    gross_margin_pct,
    revenue_share_pct,
    cumulative_revenue_pct,
    CASE
        WHEN cumulative_revenue_pct <= 70.0 THEN 'A (Core Revenue)'
        WHEN cumulative_revenue_pct <= 90.0 THEN 'B (Moderate)'
        ELSE 'C (Long Tail)'
    END AS abc_class,
    lead_time_days,
    current_stock,
    ROUND(current_stock / NULLIF(avg_daily_units, 0), 1) AS est_days_of_cover
FROM ranked
ORDER BY revenue DESC;


-- @name: day_of_week_and_payday_effect
WITH daily_totals AS (
    SELECT
        CAST(order_date AS DATE) AS dt,
        STRFTIME(CAST(order_date AS DATE), '%a') AS day_name,
        EXTRACT(ISODOW FROM CAST(order_date AS DATE)) AS iso_dow,
        CASE
            WHEN EXTRACT(DAY FROM CAST(order_date AS DATE)) >= 25
              OR EXTRACT(DAY FROM CAST(order_date AS DATE)) <= 3
            THEN 'Payday Window (25th-3rd)'
            ELSE 'Regular Days (4th-24th)'
        END AS payday_period,
        SUM(quantity) AS daily_units,
        SUM(gross_revenue) AS daily_revenue
    FROM clean_sales
    GROUP BY 1, 2, 3, 4
)
SELECT
    iso_dow,
    day_name,
    payday_period,
    COUNT(*) AS num_days,
    ROUND(AVG(daily_units), 2) AS avg_daily_units,
    ROUND(AVG(daily_revenue), 2) AS avg_daily_revenue
FROM daily_totals
GROUP BY 1, 2, 3
ORDER BY iso_dow, payday_period;
