"""Automated end-to-end test suite for the Sales Cleaner & Demand Forecasting pipeline."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from src.analytics import build_daily_sku_panel, load_named_queries, run_business_kpis
from src.cleaner import clean_sales_files, export_clean_excel
from src.forecasting import (
    build_restock_recommendations,
    evaluate_and_select_models,
    forecast_future_recursive,
    run_time_series_diagnostics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


@pytest.fixture(scope="module")
def cleaned_bundle():
    sales_files = sorted(RAW_DIR.glob("sales_*.xlsx"))
    catalog_path = RAW_DIR / "product_catalog.xlsx"
    return clean_sales_files(sales_files, catalog_source=catalog_path)


@pytest.fixture(scope="module")
def daily_panel(cleaned_bundle):
    return build_daily_sku_panel(cleaned_bundle.clean_sales, cleaned_bundle.catalog)


def test_cleaning_row_accounting_is_exact(cleaned_bundle):
    """Every raw row must be accounted for across clean, returns, quarantine, or duplicates."""
    r = cleaned_bundle.report
    accounted = (
        r.clean_sales_rows
        + r.returns_separated
        + r.missing_date_quarantined
        + r.missing_quantity_quarantined
        + r.extreme_outliers_quarantined
        + r.invalid_price_quarantined
        + r.exact_duplicates_removed
    )
    assert r.files_processed == 3
    assert r.banner_rows_skipped == 3  # 3 banner/blank rows in sales_retail_pos.xlsx
    assert accounted == r.raw_rows_total
    assert r.missing_prices_imputed > 0
    assert r.non_iso_dates_standardized > 0
    assert r.currency_strings_repaired > 0


def test_clean_sales_constraints_and_excel_export(cleaned_bundle):
    """Cleaned sales must have valid positive quantities/prices and export cleanly to 4 Excel tabs."""
    df = cleaned_bundle.clean_sales
    assert (df["quantity"] > 0).all()
    assert (df["quantity"] <= 100).all()
    assert (df["unit_price"] > 0).all()
    assert df["order_date"].notna().all()
    assert (cleaned_bundle.returns["quantity"] < 0).all()

    xlsx_bytes = export_clean_excel(cleaned_bundle)
    wb = openpyxl.load_workbook(BytesIO(xlsx_bytes), read_only=True)
    assert wb.sheetnames == ["Data_Quality_Audit", "Clean_Sales", "Returns_Log", "Quarantined_Rows"]


def test_duckdb_sql_kpis_and_continuous_panel(cleaned_bundle, daily_panel):
    """All 5 SQL KPIs run cleanly and the daily SKU panel has zero calendar gaps."""
    queries = load_named_queries()
    assert len(queries) == 5

    kpis = run_business_kpis(
        cleaned_bundle.clean_sales,
        cleaned_bundle.returns,
        cleaned_bundle.catalog,
    )
    assert set(kpis.keys()) == set(queries.keys())
    exec_row = kpis["executive_summary"].iloc[0]
    assert exec_row["total_revenue"] > 1_000_000
    assert 0 < exec_row["gross_margin_pct"] < 100
    assert len(kpis["sku_abc_pareto"]) == 8

    # Complete continuous calendar grid: 8 SKUs x 731 days (2024 leap year + 2025)
    assert len(daily_panel) == 8 * 731
    assert daily_panel.isna().sum().sum() == 0


def test_forecasting_beats_baseline_and_restock_invariants(cleaned_bundle, daily_panel):
    """Selected model must beat SeasonalNaive-7 on both Validation & Test and react to promo scenarios."""
    diag = run_time_series_diagnostics(daily_panel)
    assert diag.adf_diff_pvalue < 0.01  # First-differenced series is stationary

    eval_res = evaluate_and_select_models(daily_panel)
    val_cmp = eval_res["val_comparison"].set_index("Model")
    test_cmp = eval_res["test_comparison"].set_index("Model")
    winner = eval_res["winner_name"]

    assert val_cmp.loc[winner, "Val_WAPE_pct"] < val_cmp.loc["SeasonalNaive-7 (Baseline)", "Val_WAPE_pct"]
    assert test_cmp.loc[winner, "Test_WAPE_pct"] < test_cmp.loc["SeasonalNaive-7 (Baseline)", "Test_WAPE_pct"]
    assert test_cmp.loc[winner, "Test_WAPE_pct"] < 20.0

    # Forward forecast sanity: 15% planned discount should lift total predicted units vs 0% discount
    fc_base = forecast_future_recursive(
        daily_panel, eval_res["prod_model"], eval_res["origin_date"], horizon_days=30, planned_discount_pct=0.0
    )
    fc_promo = forecast_future_recursive(
        daily_panel, eval_res["prod_model"], eval_res["origin_date"], horizon_days=30, planned_discount_pct=0.15
    )
    assert len(fc_base) == 8 * 30
    assert (fc_base["predicted_units"] >= 0).all()
    assert fc_promo["predicted_units"].sum() > fc_base["predicted_units"].sum()

    restock = build_restock_recommendations(fc_base, cleaned_bundle.catalog, eval_res["sku_error_slices"])
    assert len(restock) == 8
    assert (restock["safety_stock_units"] > 0).all()
    assert (restock["recommended_order_qty"] >= 0).all()


def test_streamlit_app_smoke():
    """Streamlit app should render cleanly on built-in demo data with zero exceptions."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.tabs) >= 4
