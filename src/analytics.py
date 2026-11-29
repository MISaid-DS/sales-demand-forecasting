"""DuckDB SQL analytics engine for retail KPI reporting.

Loads cleaned transaction tables into DuckDB (in-memory or persistent file)
and executes named analytical SQL queries stored in `sql/business_kpis.sql`.
"""

from __future__ import annotations

from pathlib import Path
import re

import duckdb
import pandas as pd


SQL_FILE = Path(__file__).resolve().parents[1] / "sql" / "business_kpis.sql"


def load_named_queries(sql_path: Path | str = SQL_FILE) -> dict[str, str]:
    """Parse named SQL queries marked by `-- @name: <query_name>`."""
    text = Path(sql_path).read_text(encoding="utf-8")
    pattern = re.compile(r"^--\s*@name:\s*([a-zA-Z0-9_]+)\s*$", re.MULTILINE)
    matches = list(pattern.finditer(text))

    queries: dict[str, str] = {}
    for idx, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        queries[name] = text[start:end].strip()
    return queries


def run_business_kpis(
    clean_sales: pd.DataFrame,
    returns: pd.DataFrame,
    catalog: pd.DataFrame,
    db_path: Path | str | None = None,
    sql_path: Path | str = SQL_FILE,
) -> dict[str, pd.DataFrame]:
    """Register tables in DuckDB and execute all named KPI queries."""
    conn_target = str(db_path) if db_path is not None else ":memory:"
    queries = load_named_queries(sql_path)

    with duckdb.connect(conn_target) as con:
        con.register("clean_sales_df", clean_sales)
        con.register("returns_df", returns)
        con.register("catalog_df", catalog)

        con.execute("CREATE OR REPLACE TABLE clean_sales AS SELECT * FROM clean_sales_df")
        con.execute("CREATE OR REPLACE TABLE returns AS SELECT * FROM returns_df")
        con.execute("CREATE OR REPLACE TABLE product_catalog AS SELECT * FROM catalog_df")

        results = {name: con.execute(sql).df() for name, sql in queries.items()}

    return results


def build_daily_sku_panel(clean_sales: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Create a complete continuous daily (date x sku) demand panel using DuckDB SQL.

    Filling zero-demand days is essential before time-series forecasting so rolling
    lags and seasonal features stay aligned to true calendar days.
    """
    sql = """
    WITH date_bounds AS (
        SELECT
            MIN(CAST(order_date AS DATE)) AS min_dt,
            MAX(CAST(order_date AS DATE)) AS max_dt
        FROM clean_sales
    ),
    calendar AS (
        SELECT UNNEST(GENERATE_SERIES(min_dt, max_dt, INTERVAL 1 DAY))::DATE AS order_date
        FROM date_bounds
    ),
    skus AS (
        SELECT DISTINCT sku, product_name, category, base_price, unit_cost, lead_time_days, current_stock
        FROM product_catalog
    ),
    grid AS (
        SELECT c.order_date, s.*
        FROM calendar c
        CROSS JOIN skus s
    ),
    daily_agg AS (
        SELECT
            CAST(order_date AS DATE) AS order_date,
            sku,
            SUM(quantity) AS units_sold,
            ROUND(SUM(gross_revenue), 2) AS revenue,
            ROUND(SUM(gross_profit), 2) AS profit,
            ROUND(AVG(discount_pct), 4) AS avg_discount_pct,
            MAX(CASE WHEN discount_pct > 0 THEN 1 ELSE 0 END) AS is_promo_day
        FROM clean_sales
        GROUP BY 1, 2
    )
    SELECT
        g.order_date,
        g.sku,
        g.product_name,
        g.category,
        g.base_price,
        g.unit_cost,
        g.lead_time_days,
        g.current_stock,
        COALESCE(a.units_sold, 0) AS units_sold,
        COALESCE(a.revenue, 0.0) AS revenue,
        COALESCE(a.profit, 0.0) AS profit,
        COALESCE(a.avg_discount_pct, 0.0) AS avg_discount_pct,
        COALESCE(a.is_promo_day, 0) AS is_promo_day
    FROM grid g
    LEFT JOIN daily_agg a
      ON g.order_date = a.order_date
     AND g.sku = a.sku
    ORDER BY g.sku, g.order_date;
    """
    with duckdb.connect(":memory:") as con:
        con.register("clean_sales", clean_sales)
        con.register("product_catalog", catalog)
        panel = con.execute(sql).df()
    panel["order_date"] = pd.to_datetime(panel["order_date"])
    return panel


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    proc = root / "data" / "processed"
    raw = root / "data" / "raw"

    sales_df = pd.read_csv(proc / "clean_sales.csv", parse_dates=["order_date"])
    returns_df = pd.read_csv(proc / "returns.csv", parse_dates=["order_date"])
    catalog_df = pd.read_excel(raw / "product_catalog.xlsx", engine="openpyxl")

    kpis = run_business_kpis(sales_df, returns_df, catalog_df, db_path=proc / "sales_analytics.duckdb")
    for name, df in kpis.items():
        print(f"\n=== SQL KPI: {name} ===")
        print(df.head(12).to_string(index=False))

    panel = build_daily_sku_panel(sales_df, catalog_df)
    panel.to_csv(proc / "daily_sku_panel.csv", index=False)
    print(f"\nSaved continuous daily SKU panel: {len(panel)} rows ({panel['sku'].nunique()} SKUs x {panel['order_date'].nunique()} days)")
