"""Interactive Streamlit Web App: Retail Sales Cleaner & Demand Forecasting Studio.

Unifies all stages of the portfolio pipeline in one executive-ready web interface:
  1. Multi-channel messy Excel/CSV cleaning + Data Quality Audit + 4-sheet Excel export
  2. DuckDB SQL Business KPIs (Executive summary, MoM growth, Channel split, ABC Pareto, Payday effect)
  3. Leak-free chronological ML/time-series model benchmark + slice error diagnostics
  4. Interactive 30-day forward demand forecast + dynamic Safety Stock Restock Advisor
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics import SQL_FILE, build_daily_sku_panel, run_business_kpis
from src.cleaner import CleaningResult, clean_sales_files, export_clean_excel
from src.forecasting import (
    build_restock_recommendations,
    evaluate_and_select_models,
    forecast_future_recursive,
    run_time_series_diagnostics,
)

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

SERVICE_LEVEL_MAP = {
    "90% Service Level (Z = 1.28)": 1.28,
    "95% Service Level (Z = 1.65) — Recommended": 1.65,
    "99% Service Level (Z = 2.33)": 2.33,
}


def _synthesize_fallback_catalog(clean_sales: pd.DataFrame) -> pd.DataFrame:
    """Create an estimated catalog when custom sales files are uploaded without a catalog file."""
    grouped = (
        clean_sales.groupby("sku", as_index=False)
        .agg(
            product_name=("product_name", "first"),
            category=("category", "first"),
            base_price=("unit_price", "median"),
            total_units=("quantity", "sum"),
        )
    )
    grouped["product_name"] = grouped["product_name"].fillna(grouped["sku"])
    grouped["category"] = grouped["category"].fillna("General")
    grouped["unit_cost"] = (grouped["base_price"] * 0.55).round(2)
    grouped["lead_time_days"] = 5
    grouped["current_stock"] = np.maximum((grouped["total_units"] / 30.0).round().astype(int), 25)
    return grouped.drop(columns=["total_units"])


@st.cache_data(show_spinner=False)
def load_and_process_default(max_valid_qty: int) -> dict[str, Any]:
    """Run cleaning, SQL analytics, diagnostics, and model evaluation on built-in sample data."""
    sales_files = sorted(RAW_DIR.glob("sales_*.xlsx"))
    catalog_path = RAW_DIR / "product_catalog.xlsx"

    cleaning_res = clean_sales_files(sales_files, catalog_source=catalog_path, max_valid_qty=max_valid_qty)
    kpis = run_business_kpis(cleaning_res.clean_sales, cleaning_res.returns, cleaning_res.catalog)
    panel = build_daily_sku_panel(cleaning_res.clean_sales, cleaning_res.catalog)
    diag = run_time_series_diagnostics(panel)
    eval_res = evaluate_and_select_models(panel)
    excel_bytes = export_clean_excel(cleaning_res)

    return {
        "cleaning": cleaning_res,
        "kpis": kpis,
        "panel": panel,
        "diagnostics": diag,
        "eval_res": eval_res,
        "excel_bytes": excel_bytes,
        "used_fallback_catalog": False,
        "can_forecast": True,
    }


def process_uploaded_files(
    uploaded_sales: list[Any],
    uploaded_catalog: Any | None,
    max_valid_qty: int,
) -> dict[str, Any]:
    """Run cleaning, SQL KPIs, and (if sufficient history) forecasting on user-uploaded files."""
    sources = [(f.name, BytesIO(f.getvalue())) for f in uploaded_sales]
    cat_buf = BytesIO(uploaded_catalog.getvalue()) if uploaded_catalog is not None else None

    cleaning_res = clean_sales_files(sources, catalog_source=cat_buf, max_valid_qty=max_valid_qty)
    used_fallback = False
    if cleaning_res.catalog.empty:
        used_fallback = True
        fallback_cat = _synthesize_fallback_catalog(cleaning_res.clean_sales)
        # Recompute financial margins with estimated cost
        cs = cleaning_res.clean_sales.merge(
            fallback_cat[["sku", "unit_cost"]].rename(columns={"unit_cost": "unit_cost_est"}),
            on="sku",
            how="left",
        )
        cs["unit_cost"] = cs["unit_cost"].combine_first(cs["unit_cost_est"])
        cs = cs.drop(columns=["unit_cost_est"])
        cs["cogs"] = (cs["quantity"] * cs["unit_cost"]).round(2)
        cs["gross_profit"] = (cs["gross_revenue"] - cs["cogs"]).round(2)
        cs["gross_margin_pct"] = np.where(
            cs["gross_revenue"] > 0, (cs["gross_profit"] / cs["gross_revenue"] * 100.0).round(2), np.nan
        )
        cleaning_res = CleaningResult(
            clean_sales=cs,
            returns=cleaning_res.returns,
            quarantine=cleaning_res.quarantine,
            catalog=fallback_cat,
            report=cleaning_res.report,
        )

    kpis = run_business_kpis(cleaning_res.clean_sales, cleaning_res.returns, cleaning_res.catalog)
    panel = build_daily_sku_panel(cleaning_res.clean_sales, cleaning_res.catalog)
    excel_bytes = export_clean_excel(cleaning_res)

    n_days = panel["order_date"].nunique()
    can_forecast = n_days >= 120
    diag = None
    eval_res = None
    if can_forecast:
        dates_sorted = sorted(panel["order_date"].unique())
        tr_end = pd.Timestamp(dates_sorted[int(n_days * 0.70)])
        va_end = pd.Timestamp(dates_sorted[int(n_days * 0.85)])
        diag = run_time_series_diagnostics(panel)
        eval_res = evaluate_and_select_models(panel, train_end=tr_end, val_end=va_end)

    return {
        "cleaning": cleaning_res,
        "kpis": kpis,
        "panel": panel,
        "diagnostics": diag,
        "eval_res": eval_res,
        "excel_bytes": excel_bytes,
        "used_fallback_catalog": used_fallback,
        "can_forecast": can_forecast,
    }


def _style_status(val: str) -> str:
    if "CRITICAL" in str(val):
        return "background-color: #FADBD8; color: #922B21; font-weight: 600;"
    if "REORDER" in str(val):
        return "background-color: #FCF3CF; color: #9A7D0A; font-weight: 600;"
    return "background-color: #D5F5E3; color: #1E8449; font-weight: 600;"


def main() -> None:
    st.set_page_config(
        page_title="Retail Sales Cleaner & Demand Forecasting",
        page_icon="📊",
        layout="wide",
    )

    st.title("Retail Sales Cleaner & Demand Forecasting Studio")
    st.caption(
        "End-to-End Portfolio App: Multi-Channel Excel Automation · DuckDB SQL Analytics · "
        "Leak-Free Time-Series ML · Dynamic Safety-Stock Restock Advisor"
    )

    # Sidebar controls
    with st.sidebar:
        st.header("1. Data Source")
        mode = st.radio(
            "Choose dataset mode",
            ["Built-in Demo (2-Year Messy Multi-Channel)", "Upload Your Own Excel / CSV"],
        )
        max_valid_qty = st.slider(
            "Max Valid Qty per Order Line (Outlier Cap)",
            min_value=25,
            max_value=500,
            value=100,
            step=25,
            help="Order lines above this quantity are quarantined as potential data-entry typos.",
        )

        uploaded_sales = None
        uploaded_catalog = None
        if mode.startswith("Upload"):
            uploaded_sales = st.file_uploader(
                "Upload 1 or more raw sales files (.xlsx / .csv)",
                type=["xlsx", "csv"],
                accept_multiple_files=True,
            )
            uploaded_catalog = st.file_uploader(
                "Optional: Upload product_catalog.xlsx",
                type=["xlsx"],
                accept_multiple_files=False,
            )

        st.divider()
        st.header("2. Forecast & Inventory Planner")
        horizon_days = st.slider("Forecast Horizon (Days)", min_value=14, max_value=60, value=30, step=1)
        planned_discount_pct = (
            st.slider(
                "What-If Planned Promo Discount (%)",
                min_value=0,
                max_value=25,
                value=0,
                step=5,
                help="Simulate how a planned store-wide discount lifts forecasted unit demand & restock needs.",
            )
            / 100.0
        )
        service_label = st.selectbox("Target Inventory Service Level", list(SERVICE_LEVEL_MAP.keys()), index=1)
        service_z = SERVICE_LEVEL_MAP[service_label]

    # Load data based on selected mode
    if mode.startswith("Upload"):
        if not uploaded_sales:
            st.info(
                "Upload one or more Excel/CSV sales files in the sidebar to run the automated cleaner, "
                "SQL KPI engine, and forecasting pipeline — or switch back to **Built-in Demo**."
            )
            return
        with st.spinner("Cleaning uploaded files, running DuckDB SQL KPIs, and fitting models..."):
            try:
                bundle = process_uploaded_files(uploaded_sales, uploaded_catalog, max_valid_qty)
            except Exception as exc:
                st.error(f"Could not process uploaded file(s): {exc}")
                return
        if bundle["used_fallback_catalog"]:
            st.warning(
                "No `product_catalog.xlsx` uploaded — synthesized estimated unit costs (55% of median price), "
                "5-day lead times, and baseline stock levels so SQL KPIs and restock calculations can still run."
            )
    else:
        with st.spinner("Running automated cleaning, DuckDB SQL KPIs, and model benchmark..."):
            bundle = load_and_process_default(max_valid_qty)

    cleaning: CleaningResult = bundle["cleaning"]
    kpis: dict[str, pd.DataFrame] = bundle["kpis"]
    panel: pd.DataFrame = bundle["panel"]
    report = cleaning.report

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Data Cleaning & Audit",
            "2. SQL Business KPIs",
            "3. Model Benchmark & Error Analysis",
            "4. Forecast & Restock Advisor",
        ]
    )

    # =========================================================================
    # TAB 1: DATA CLEANING & AUDIT
    # =========================================================================
    with tab1:
        st.subheader("Automated Multi-Channel Spreadsheet Cleaning")
        issues_caught = (
            report.exact_duplicates_removed
            + report.missing_date_quarantined
            + report.missing_quantity_quarantined
            + report.extreme_outliers_quarantined
            + report.invalid_price_quarantined
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Rows Ingested", f"{report.raw_rows_total:,}", f"{report.files_processed} files")
        c2.metric("Validated Clean Sales", f"{report.clean_sales_rows:,}", f"{report.returns_separated:,} returns isolated")
        c3.metric("Formats Auto-Repaired", f"{report.non_iso_dates_standardized + report.currency_strings_repaired + report.text_fields_standardized:,}", "Dates, currency & SKUs")
        c4.metric("Duplicates & Outliers Caught", f"{issues_caught:,}", f"{report.missing_prices_imputed:,} prices imputed")

        col_left, col_right = st.columns([3, 2])
        with col_left:
            st.markdown("#### Data Quality Audit Log")
            st.dataframe(report.to_dataframe(), hide_index=True, width="stretch")
        with col_right:
            st.markdown("#### Source File Ingestion Summary")
            st.dataframe(pd.DataFrame(report.file_details), hide_index=True, width="stretch")
            st.download_button(
                label="Download Cleaned 4-Sheet Excel Report (.xlsx)",
                data=bundle["excel_bytes"],
                file_name="cleaned_sales_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                width="stretch",
            )
            st.caption(
                "Includes 4 formatted tabs with frozen headers and auto-fitted columns: "
                "`Data_Quality_Audit`, `Clean_Sales`, `Returns_Log`, and `Quarantined_Rows`."
            )

        with st.expander("Preview Cleaned Sales, Separated Returns & Quarantined Rows"):
            sub_a, sub_b, sub_c = st.tabs(["Clean Sales (First 100)", "Returns Log", "Quarantined Rows"])
            with sub_a:
                st.dataframe(cleaning.clean_sales.head(100), hide_index=True, width="stretch")
            with sub_b:
                st.dataframe(cleaning.returns.head(100), hide_index=True, width="stretch")
            with sub_c:
                st.dataframe(cleaning.quarantine.head(100), hide_index=True, width="stretch")

    # =========================================================================
    # TAB 2: SQL BUSINESS KPIS (DUCKDB)
    # =========================================================================
    with tab2:
        st.subheader("Executive Retail KPIs Powered by DuckDB SQL")
        exec_row = kpis["executive_summary"].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Gross Revenue", f"${exec_row['total_revenue']:,.2f}", f"{int(exec_row['total_units_sold']):,} units")
        k2.metric("Gross Profit", f"${exec_row['total_profit']:,.2f}", f"{exec_row['gross_margin_pct']:.2f}% margin")
        k3.metric("Total Orders", f"{int(exec_row['total_orders']):,}", f"AOV ${exec_row['avg_order_value']:,.2f}")
        k4.metric("Unit Return Rate", f"{exec_row['unit_return_rate_pct']:.2f}%", f"${exec_row['total_refunds']:,.2f} refunded")

        # Row 1: Monthly Revenue + MoM Growth & Channel Split
        ch_left, ch_right = st.columns([3, 2])
        with ch_left:
            monthly = kpis["monthly_revenue_growth"].copy()
            fig_m = make_subplots(specs=[[{"secondary_y": True}]])
            fig_m.add_trace(
                go.Bar(
                    x=monthly["month_start"],
                    y=monthly["revenue"],
                    name="Monthly Revenue ($)",
                    marker_color="#1F4E79",
                    opacity=0.88,
                ),
                secondary_y=False,
            )
            fig_m.add_trace(
                go.Scatter(
                    x=monthly["month_start"],
                    y=monthly["mom_revenue_growth_pct"],
                    name="MoM Growth (%)",
                    mode="lines+markers",
                    line=dict(color="#E67E22", width=2.2),
                ),
                secondary_y=True,
            )
            fig_m.update_layout(
                title="Monthly Revenue & MoM Growth (%) — SQL Window Function LAG()",
                height=380,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=10, r=10, t=55, b=10),
            )
            fig_m.update_yaxes(title_text="Revenue ($)", secondary_y=False)
            fig_m.update_yaxes(title_text="MoM Growth (%)", secondary_y=True)
            st.plotly_chart(fig_m, width="stretch")

        with ch_right:
            ch_df = kpis["channel_performance"]
            fig_ch = px.bar(
                ch_df,
                x="channel",
                y="revenue",
                text="revenue_share_pct",
                color="channel",
                title="Revenue & Share (%) by Sales Channel",
                color_discrete_sequence=["#1F4E79", "#2E86C1", "#5DADE2"],
            )
            fig_ch.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_ch.update_layout(showlegend=False, height=380, yaxis_title="Revenue ($)", xaxis_title="")
            st.plotly_chart(fig_ch, width="stretch")

        # Row 2: SKU ABC Pareto & Payday Effect
        p_left, p_right = st.columns([3, 2])
        with p_left:
            abc_df = kpis["sku_abc_pareto"].copy()
            fig_abc = make_subplots(specs=[[{"secondary_y": True}]])
            fig_abc.add_trace(
                go.Bar(
                    x=abc_df["sku"],
                    y=abc_df["revenue"],
                    name="SKU Revenue ($)",
                    marker_color="#2E86C1",
                    customdata=abc_df[["product_name", "abc_class"]],
                    hovertemplate="<b>%{x}</b> (%{customdata[0]})<br>Revenue: $%{y:,.2f}<br>Class: %{customdata[1]}<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_abc.add_trace(
                go.Scatter(
                    x=abc_df["sku"],
                    y=abc_df["cumulative_revenue_pct"],
                    name="Cumulative Share (%)",
                    mode="lines+markers",
                    line=dict(color="#C0392B", width=2.3),
                ),
                secondary_y=True,
            )
            fig_abc.update_layout(
                title="SKU ABC / Pareto Analysis — SQL SUM() OVER()",
                height=370,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=10, r=10, t=55, b=10),
            )
            fig_abc.update_yaxes(title_text="Revenue ($)", secondary_y=False)
            fig_abc.update_yaxes(title_text="Cumulative %", range=[0, 108], secondary_y=True)
            st.plotly_chart(fig_abc, width="stretch")

        with p_right:
            payday_df = kpis["day_of_week_and_payday_effect"]
            fig_pd = px.bar(
                payday_df,
                x="day_name",
                y="avg_daily_units",
                color="payday_period",
                barmode="group",
                title="Payday Window (25th–3rd) vs Regular Days",
                color_discrete_map={
                    "Payday Window (25th-3rd)": "#1F4E79",
                    "Regular Days (4th-24th)": "#AEB6BF",
                },
            )
            fig_pd.update_layout(
                height=370,
                xaxis_title="",
                yaxis_title="Avg Daily Units",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=""),
            )
            st.plotly_chart(fig_pd, width="stretch")

        st.markdown("#### SKU Inventory & ABC Classification Table")
        st.dataframe(kpis["sku_abc_pareto"], hide_index=True, width="stretch")

        with st.expander("View Underlying DuckDB SQL Queries (sql/business_kpis.sql)"):
            st.code(SQL_FILE.read_text(encoding="utf-8"), language="sql")

    # =========================================================================
    # TAB 3: MODEL BENCHMARK & ERROR ANALYSIS
    # =========================================================================
    with tab3:
        st.subheader("Chronological Time-Series Model Comparison & Diagnostics")
        if not bundle["can_forecast"]:
            st.warning("At least 120 daily periods are required for chronological Train/Validation/Test benchmarking.")
        else:
            eval_res = bundle["eval_res"]
            diag = bundle["diagnostics"]
            val_cmp = eval_res["val_comparison"]
            test_cmp = eval_res["test_comparison"]
            winner = eval_res["winner_name"]

            win_row = test_cmp[test_cmp["Model"] == winner].iloc[0]
            base_row = test_cmp[test_cmp["Model"].str.startswith("SeasonalNaive")].iloc[0]
            rel_gain = (base_row["Test_WAPE_pct"] - win_row["Test_WAPE_pct"]) / base_row["Test_WAPE_pct"] * 100.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Selected Winner (on Val)", winner.split(" (")[0], f"Test WAPE {win_row['Test_WAPE_pct']:.2f}%")
            m2.metric("Error Reduction vs Baseline", f"-{base_row['Test_WAPE_pct'] - win_row['Test_WAPE_pct']:.2f} pts", f"{rel_gain:.1f}% relative drop")
            m3.metric("Test MAE / Bias", f"{win_row['Test_MAE']:.2f} units", f"Bias {win_row['Test_Bias_pct']:+.2f}%")
            m4.metric("ADF Stationarity (Raw → Diff)", f"p = {diag.adf_level_pvalue:.3f}", f"1st Diff p = {diag.adf_diff_pvalue:.4f}")

            merged_cmp = val_cmp[["Model", "Val_WAPE_pct"]].merge(test_cmp[["Model", "Test_WAPE_pct"]], on="Model")
            melted = merged_cmp.melt(id_vars="Model", var_name="Split", value_name="WAPE (%)")
            melted["Split"] = melted["Split"].map({"Val_WAPE_pct": "Validation", "Test_WAPE_pct": "Test (Holdout)"})

            fig_cmp = px.bar(
                melted,
                y="Model",
                x="WAPE (%)",
                color="Split",
                barmode="group",
                orientation="h",
                text="WAPE (%)",
                title="Model Benchmark: Lower WAPE (%) Is Better",
                color_discrete_sequence=["#5DADE2", "#1F4E79"],
            )
            fig_cmp.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_cmp.update_layout(height=360, xaxis_range=[0, float(melted["WAPE (%)"].max()) + 6])
            st.plotly_chart(fig_cmp, width="stretch")

            t_left, t_right = st.columns(2)
            with t_left:
                st.markdown("#### Validation Leaderboard (Model Selection)")
                st.dataframe(val_cmp, hide_index=True, width="stretch")
            with t_right:
                st.markdown("#### Untouched Test Set Leaderboard")
                st.dataframe(test_cmp, hide_index=True, width="stretch")

            st.divider()
            st.markdown("#### Test Set Fit: Actual vs Predicted")
            te_df = eval_res["test_eval_df"]
            sku_options = ["All SKUs (Store Total)"] + sorted(te_df["sku"].unique().tolist())
            selected_sku_te = st.selectbox("Inspect Test Set Fit for:", sku_options, key="test_sku_select")

            if selected_sku_te == "All SKUs (Store Total)":
                plot_te = te_df.groupby("order_date", as_index=False)[["units_sold", "pred_naive", "pred_winner"]].sum()
                chart_title = "Test Set: Total Daily Store Demand (Actual vs Predicted)"
            else:
                plot_te = te_df[te_df["sku"] == selected_sku_te].sort_values("order_date")
                pname = plot_te["product_name"].iloc[0]
                chart_title = f"Test Set: {selected_sku_te} — {pname}"

            fig_te = go.Figure()
            fig_te.add_trace(go.Scatter(x=plot_te["order_date"], y=plot_te["units_sold"], name="Actual", line=dict(color="#1B2631", width=2.2)))
            fig_te.add_trace(go.Scatter(x=plot_te["order_date"], y=plot_te["pred_naive"], name="SeasonalNaive-7", line=dict(color="#95A5A6", dash="dot", width=1.6)))
            fig_te.add_trace(go.Scatter(x=plot_te["order_date"], y=plot_te["pred_winner"], name=winner, line=dict(color="#2E86C1", width=2.4)))
            fig_te.update_layout(title=chart_title, height=370, yaxis_title="Units Sold", legend=dict(orientation="h", y=1.08))
            st.plotly_chart(fig_te, width="stretch")

            s_left, s_right = st.columns([3, 2])
            with s_left:
                st.markdown("#### Slice-Based Error Analysis by SKU (Test Set)")
                st.dataframe(eval_res["sku_error_slices"], hide_index=True, width="stretch")
            with s_right:
                st.markdown("#### Payday vs Regular Days Consistency")
                st.dataframe(eval_res["payday_error_slices"], hide_index=True, width="stretch")
                st.info(
                    "**Why Log-Target (`log1p`/`expm1`) won:** Transforming unit demand into log-space converts "
                    "seasonal & promo terms into proportional percentage lifts across both fast-moving and slow-moving "
                    "SKUs—cutting low-volume `SKU-105` error by ~15 WAPE points while smoothly extrapolating trend."
                )

    # =========================================================================
    # TAB 4: FORECAST & RESTOCK ADVISOR
    # =========================================================================
    with tab4:
        st.subheader(f"{horizon_days}-Day Demand Forecast & Inventory Restock Advisor")
        if not bundle["can_forecast"]:
            st.warning("Forecasting requires at least 120 days of historical daily data.")
        else:
            eval_res = bundle["eval_res"]
            fc_df = forecast_future_recursive(
                panel,
                eval_res["prod_model"],
                origin_date=eval_res["origin_date"],
                horizon_days=horizon_days,
                planned_discount_pct=planned_discount_pct,
            )
            restock_df = build_restock_recommendations(
                fc_df,
                cleaning.catalog,
                eval_res["sku_error_slices"],
                service_level_z=service_z,
            )

            urgent_df = restock_df[restock_df["status"] != "HEALTHY"]
            f1, f2, f3, f4 = st.columns(4)
            f1.metric(f"Forecasted Demand ({horizon_days}d)", f"{fc_df['predicted_units'].sum():,.0f} units", f"Promo: {int(planned_discount_pct * 100)}%")
            f2.metric(f"Projected Revenue ({horizon_days}d)", f"${fc_df['predicted_revenue'].sum():,.2f}")
            f3.metric("SKUs Flagged to Reorder", f"{len(urgent_df)} / {len(restock_df)}", "Stock <= Reorder Point")
            f4.metric("Immediate Restock Budget", f"${urgent_df['est_restock_cost_usd'].sum():,.2f}", f"All SKUs: ${restock_df['est_restock_cost_usd'].sum():,.2f}")

            fc_sku_options = ["All SKUs (Store Total)"] + sorted(fc_df["sku"].unique().tolist())
            selected_sku_fc = st.selectbox("Inspect Forward Forecast for:", fc_sku_options, key="fc_sku_select")

            if selected_sku_fc == "All SKUs (Store Total)":
                recent_hist = panel.groupby("order_date", as_index=False)["units_sold"].sum().tail(60)
                fc_plot = fc_df.groupby("order_date", as_index=False)["predicted_units"].sum()
                fc_title = f"Total Store Demand: Last 60 Days Actual + Next {horizon_days} Days Forecast"
            else:
                recent_hist = panel[panel["sku"] == selected_sku_fc].sort_values("order_date").tail(60)
                fc_plot = fc_df[fc_df["sku"] == selected_sku_fc].sort_values("order_date")
                pname = fc_plot["product_name"].iloc[0]
                fc_title = f"{selected_sku_fc} ({pname}): Last 60 Days Actual + Next {horizon_days} Days Forecast"

            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Scatter(x=recent_hist["order_date"], y=recent_hist["units_sold"], name="Recent 60d Actual", line=dict(color="#2C3E50", width=2.1))
            )
            fig_fc.add_trace(
                go.Scatter(x=fc_plot["order_date"], y=fc_plot["predicted_units"], name=f"Next {horizon_days}d Forecast", line=dict(color="#27AE60", width=2.4, dash="dash"))
            )
            fig_fc.update_layout(title=fc_title, height=380, yaxis_title="Daily Units", legend=dict(orientation="h", y=1.08))
            st.plotly_chart(fig_fc, width="stretch")

            st.markdown("#### Actionable Inventory Restock Plan")
            horizon_col = f"forecast_{horizon_days}d_units"
            display_restock = restock_df.rename(columns={"forecast_30d_units": horizon_col})
            styled_restock = display_restock.style.map(_style_status, subset=["status"]).format(
                {
                    "forecast_lead_time_units": "{:.1f}",
                    horizon_col: "{:.1f}",
                    "days_of_supply_fc": "{:.1f}",
                    "est_restock_cost_usd": "${:,.2f}",
                }
            )
            st.dataframe(styled_restock, hide_index=True, width="stretch")

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    label="Download Restock Order Plan (.csv)",
                    data=display_restock.to_csv(index=False).encode("utf-8"),
                    file_name="restock_order_plan.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )
            with dl2:
                st.download_button(
                    label=f"Download {horizon_days}-Day SKU Forecast (.csv)",
                    data=fc_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"daily_sku_forecast_{horizon_days}d.csv",
                    mime="text/csv",
                    width="stretch",
                )


if __name__ == "__main__":
    main()
