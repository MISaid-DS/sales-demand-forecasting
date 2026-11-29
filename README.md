# Retail Sales Cleaner & Demand Forecasting Studio

An end-to-end **Data Science & Business Analytics** portfolio project built with **Python, Excel Automation, DuckDB SQL, Time-Series Machine Learning, and Streamlit**.

It solves two high-pain operational challenges faced by retail SMEs:
1. **Messy Multi-Channel Spreadsheets:** Consolidating inconsistent Excel exports from Web Store, Marketplace, and Retail POS (different column names, banner/metadata rows, mixed date formats, dirty currency strings, duplicates, missing prices, customer returns, and typo outliers) into a clean, auditable dataset in seconds.
2. **Stockout vs. Overstock Planning:** Forecasting daily SKU-level demand without data leakage and translating model predictions + error variance into **dynamic Safety Stock, Reorder Points (ROP), and actionable Restock Orders**.

---

## Key Business & Technical Results

| Pipeline Stage | Verified Outcome |
| :--- | :--- |
| **Multi-Channel Data Cleaning** | Consolidated **29,931 raw rows** across 3 messy Excel files with **100% row accounting**: `28,470` clean sales, `730` duplicates removed, `1,453` non-ISO dates standardized, `1,138` currency strings fixed, `582` missing prices contextually imputed from catalog, `345` returns isolated, and `386` corrupted rows quarantined. |
| **DuckDB SQL Business KPIs** | `$1,223,598.68` gross revenue, `$655,436.58` gross profit (`53.57%` margin), `0.51%` unit return rate; **ABC Pareto SQL** identified 4 Class-A SKUs driving `66.31%` of revenue; SQL validated a **+20–25% Payday Window lift** (25th–3rd). |
| **Chronological ML Benchmark** | **Ridge Regression with Log-Target (`log1p`/`expm1`)** achieved **17.63% Test WAPE** (`95% CI [16.54%, 18.72%]`, `MAE 3.89`, `Bias -0.58%`) on the untouched Q4 2025 holiday quarter — a statistically significant **38.0% relative error reduction** vs. `SeasonalNaive-7` (`28.45%` WAPE). |
| **Slice Error Analysis Iteration** | Switching from additive Ridge to log-target Ridge converted seasonal/promo effects into proportional percentage lifts, slashing low-volume `SKU-105` error by **-14.89 WAPE points** (`42.86%` → `27.97%`) so **all 8 SKUs** beat the baseline. |
| **Automated Restock Advisor** | Flagged **4 priority SKUs (`REORDER NOW`)** requiring `$9,929.20` in immediate replenishment capital to protect Class-A revenue items while naturally anticipating post-holiday January normalization. |

---

## Visual Highlights

### 1. Model Comparison (Validation vs. Untouched Q4 Holiday Test Set)
![Model WAPE Comparison](reports/figures/03_model_wape_comparison.png)

### 2. Holiday Quarter Stress Test (Oct–Dec 2025): Actual vs. Predicted
![Test Actual vs Predicted](reports/figures/02_test_actual_vs_predicted.png)

### 3. Recursive 30-Day Forward Demand Forecast (Jan 2026)
![30-Day Forward Forecast](reports/figures/04_30day_forward_forecast.png)

---

## Model Benchmark Summary

All models were evaluated on a strictly chronological split (`Train: Jan 2024 – Jun 2025`, `Validation: Jul – Sep 2025`, `Test: Oct – Dec 2025`) using `scikit-learn` `Pipeline` & `ColumnTransformer` to prevent feature/scaler leakage, with lags restricted to `>= 7 days`.

| Model | Train WAPE | Val WAPE (Jul–Sep) | Test WAPE (Oct–Dec) | Test 95% Bootstrap CI | Test MAE | Test Bias |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge Log-Target (`alpha=1`) *(Selected)*** | **20.10%** | **19.47%** | **17.63%** | `[16.54%, 18.72%]` | **3.89** | **-0.58%** |
| HistGradientBoosting Poisson (`depth=3, lr=0.03`) | 19.43% | 20.44% | 18.46% | `[17.34%, 19.59%]` | 4.07 | -1.69% |
| Ridge Additive (`alpha=1`) | 20.92% | 20.02% | 19.65% | `[18.55%, 20.87%]` | 4.33 | -0.32% |
| Holt-Winters (Add Trend + Weekly) | — | 22.23% | 23.96% | `[22.89%, 25.34%]` | 5.28 | -12.26% |
| SeasonalNaive-7 *(Baseline)* | 30.88% | 28.35% | 28.45% | `[26.80%, 30.10%]` | 6.27 | -2.88% |

**Why WAPE instead of MAPE?** Daily SKU unit counts can be small or zero, causing MAPE to divide by zero or over-penalize slow-moving products. **WAPE** (`sum(|y - y_hat|) / sum(y)`) weights errors proportionally by unit volume, aligning directly with warehouse and inventory cost.

---

## Interactive Streamlit App Features

The web app ([app.py](app.py)) serves both as an executive dashboard and a live self-service tool:
- **Two Data Modes:** Explore the built-in 2-year multi-channel dataset OR upload your own messy `.xlsx`/`.csv` exports (even without a product catalog — an automatic fallback estimator prevents crashes).
- **Tab 1 — Data Cleaning & Audit:** Full row-level audit metrics, auto-skipped banner summary, and one-click download of a formatted **4-sheet Excel workbook** (`Data_Quality_Audit`, `Clean_Sales`, `Returns_Log`, `Quarantined_Rows`).
- **Tab 2 — SQL Business KPIs:** Interactive Plotly charts powered directly by DuckDB CTE & Window Function queries (`LAG()`, `SUM() OVER()`, `GENERATE_SERIES`) with an expandable SQL inspector.
- **Tab 3 — Model Benchmark & Error Analysis:** Interactive model leaderboard, per-SKU Actual vs. Predicted inspector, and Payday vs. Regular slice diagnostics.
- **Tab 4 — Forecast & Restock Advisor:** Live **What-If Promo Discount (0–25%)**, **Forecast Horizon (14–60 days)**, and **Service Level (90/95/99%)** sliders with color-coded restock status and CSV exports.

---

## Project Architecture

```text
sales-demand-forecasting/
├── .streamlit/
│   └── config.toml                 # Clean executive theme & headless server config
├── data/
│   ├── raw/                        # Messy multi-channel Excel exports & product_catalog.xlsx
│   └── processed/                  # Cleaned tables, 4-sheet Excel report, DuckDB database & forecasts
├── notebooks/
│   └── 01_eda_and_modeling.ipynb   # Full storytelling EDA, ADF diagnostics & model comparison
├── reports/
│   └── figures/                    # Publication-ready benchmark & forecast charts
├── sql/
│   └── business_kpis.sql           # 5 reusable DuckDB analytical KPI queries (CTEs & Window Functions)
├── src/
│   ├── generate_sample_data.py     # Deterministic 2-year messy multi-channel Excel generator
│   ├── cleaner.py                  # Auto-header detection, schema mapping, imputation & audit engine
│   ├── analytics.py                # DuckDB SQL runner & zero-filled continuous SKU calendar builder
│   └── forecasting.py              # Chronological split, 5-model benchmark, recursive forecast & restock math
├── tests/
│   └── test_pipeline.py            # Pytest end-to-end verification (cleaning, SQL, ML, Streamlit smoke)
├── app.py                          # Interactive Streamlit web studio
└── requirements.txt
```

---

## Quickstart (Local)

```powershell
# 1. Clone and enter the repository
git clone <your-repo-url>
cd sales-demand-forecasting

# 2. Create and activate virtual environment (Python 3.12 recommended)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Reproduce the full end-to-end pipeline
python src/generate_sample_data.py
python src/cleaner.py
python src/analytics.py
python src/forecasting.py

# 5. Run automated tests
pytest -v

# 6. Launch the interactive Streamlit web app
streamlit run app.py
```

---

## Free Deployment (Streamlit Community Cloud)

1. Push this repository to a public GitHub repository (the raw demo Excel files in `data/raw/` are ~1.2 MB total, small enough to commit directly so the live demo works immediately with zero setup).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **New app**.
3. Select your repository, branch `main`, and set **Main file path** to `app.py`.
4. Click **Deploy** — Streamlit Cloud automatically installs `requirements.txt` and gives you a permanent public URL to showcase on your CV, LinkedIn, and freelance profiles.
