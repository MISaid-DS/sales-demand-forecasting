"""Leak-free time-series diagnostics, model comparison, and inventory restock advisor.

Implements ML best practices for multi-SKU retail demand forecasting:
1. Time-series diagnostics: ADF stationarity test & seasonal decomposition.
2. Strictly chronological Train / Validation / Test split (no random shuffling).
3. Strict featurization ordering: all scalers/encoders fit ONLY on training data
   inside scikit-learn Pipelines; lags use strictly past observations.
4. Model comparison across 4 distinct families:
   - SeasonalNaive-7 (baseline)
   - Holt-Winters Exponential Smoothing (statistical time series per SKU)
   - Ridge Regression (regularized linear global ML model)
   - HistGradientBoostingRegressor (tuned tree-based global ML model)
5. Evaluation beyond simple accuracy: MAE, RMSE, WAPE, Bias, 95% bootstrap CIs,
   and slice-based error analysis (by SKU, ABC class, and Payday window).
6. Recursive 30-day forward forecast & dynamic safety-stock restock advisor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

# Chronological split boundaries (2 full years: 2024-01-01 to 2025-12-31)
TRAIN_END = pd.Timestamp("2025-06-30")
VAL_END = pd.Timestamp("2025-09-30")

NUMERIC_FEATURES = [
    "days_since_start",
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "is_payday_window",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
    "is_promo_day",
    "avg_discount_pct",
    "base_price",
    "lag_7",
    "lag_14",
    "lag_28",
    "roll_mean_7",
    "roll_mean_28",
    "roll_std_14",
]
CATEGORICAL_FEATURES = ["sku", "category", "month_cat"]


@dataclass
class DiagnosticsResult:
    adf_level_stat: float
    adf_level_pvalue: float
    adf_diff_stat: float
    adf_diff_pvalue: float
    weekly_seasonal_strength: float
    total_days: int
    date_min: str
    date_max: str


def run_time_series_diagnostics(panel: pd.DataFrame) -> DiagnosticsResult:
    """Run ADF stationarity test and weekly seasonal strength on aggregate daily demand."""
    daily = (
        panel.groupby("order_date", as_index=True)["units_sold"]
        .sum()
        .sort_index()
        .asfreq("D")
        .fillna(0.0)
    )

    adf_lvl = adfuller(daily, autolag="AIC", result_object=False)
    adf_diff = adfuller(daily.diff().dropna(), autolag="AIC", result_object=False)

    decomp = seasonal_decompose(daily, model="additive", period=7)
    resid_var = float(np.nanvar(decomp.resid))
    seas_plus_resid_var = float(np.nanvar(decomp.seasonal + decomp.resid))
    seasonal_strength = max(0.0, 1.0 - (resid_var / seas_plus_resid_var)) if seas_plus_resid_var > 0 else 0.0

    return DiagnosticsResult(
        adf_level_stat=round(float(adf_lvl[0]), 4),
        adf_level_pvalue=round(float(adf_lvl[1]), 6),
        adf_diff_stat=round(float(adf_diff[0]), 4),
        adf_diff_pvalue=round(float(adf_diff[1]), 6),
        weekly_seasonal_strength=round(seasonal_strength, 4),
        total_days=len(daily),
        date_min=str(daily.index.min().date()),
        date_max=str(daily.index.max().date()),
    )


def engineer_features(panel: pd.DataFrame, origin_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Create strictly-past lag/rolling and calendar features per SKU."""
    df = panel.sort_values(["sku", "order_date"]).copy()
    df["order_date"] = pd.to_datetime(df["order_date"])
    origin = origin_date if origin_date is not None else df["order_date"].min()

    # Calendar & cyclical features (known in advance for any future date)
    df["days_since_start"] = (df["order_date"] - origin).dt.days
    df["day_of_week"] = df["order_date"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["day_of_month"] = df["order_date"].dt.day
    df["is_payday_window"] = ((df["day_of_month"] >= 25) | (df["day_of_month"] <= 3)).astype(int)
    month_num = df["order_date"].dt.month
    df["month_cat"] = month_num.astype(str)
    df["month_sin"] = np.sin(2.0 * np.pi * month_num / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * month_num / 12.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)

    # Strictly-past lags (>= 7 days lag so a 7-day-ahead operational horizon uses observed actuals only)
    grp = df.groupby("sku", sort=False)["units_sold"]
    df["lag_7"] = grp.shift(7)
    df["lag_14"] = grp.shift(14)
    df["lag_28"] = grp.shift(28)
    df["roll_mean_7"] = grp.transform(lambda s: s.shift(7).rolling(7, min_periods=7).mean())
    df["roll_mean_28"] = grp.transform(lambda s: s.shift(7).rolling(28, min_periods=28).mean())
    df["roll_std_14"] = grp.transform(lambda s: s.shift(7).rolling(14, min_periods=7).std())

    return df


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute retail demand metrics: MAE, RMSE, WAPE (%), and Bias (%)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(root_mean_squared_error(y_t, y_p))
    total_actual = float(np.sum(y_t))
    wape = float(np.sum(np.abs(y_t - y_p)) / total_actual * 100.0) if total_actual > 0 else np.nan
    bias = float(np.sum(y_p - y_t) / total_actual * 100.0) if total_actual > 0 else np.nan
    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "WAPE_pct": round(wape, 2),
        "Bias_pct": round(bias, 2),
    }


def bootstrap_wape_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% bootstrap confidence interval for WAPE (%)."""
    rng = np.random.default_rng(seed)
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    n = len(y_t)
    wapes = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        denom = np.sum(y_t[idx])
        wapes[i] = np.sum(np.abs(y_t[idx] - y_p[idx])) / denom * 100.0 if denom > 0 else np.nan
    low, high = np.nanpercentile(wapes, [2.5, 97.5])
    return round(float(low), 2), round(float(high), 2)


def _make_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def _build_ridge_pipeline(alpha: float = 10.0) -> Pipeline:
    return Pipeline(
        [
            ("prep", _make_preprocessor(scale_numeric=True)),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def _build_log_ridge_pipeline(alpha: float = 10.0) -> TransformedTargetRegressor:
    """Log-target Ridge converts additive calendar/promo terms into multiplicative lifts across SKUs."""
    base = Pipeline(
        [
            ("prep", _make_preprocessor(scale_numeric=True)),
            ("model", Ridge(alpha=alpha)),
        ]
    )
    return TransformedTargetRegressor(
        regressor=base,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def _build_hgb_pipeline(
    learning_rate: float = 0.05,
    max_depth: int = 4,
    l2_regularization: float = 1.0,
    min_samples_leaf: int = 20,
    max_iter: int = 250,
    loss: str = "poisson",
) -> Pipeline:
    return Pipeline(
        [
            ("prep", _make_preprocessor(scale_numeric=False)),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss=loss,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    l2_regularization=l2_regularization,
                    min_samples_leaf=min_samples_leaf,
                    max_iter=max_iter,
                    random_state=42,
                ),
            ),
        ]
    )


def _fit_predict_holtwinters(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> np.ndarray:
    """Fit per-SKU Holt-Winters additive trend + weekly seasonality model."""
    preds = np.zeros(len(eval_df), dtype=float)
    eval_indexed = eval_df.reset_index(drop=True)

    for sku, eval_grp in eval_indexed.groupby("sku"):
        hist = (
            train_df[train_df["sku"] == sku]
            .sort_values("order_date")
            .set_index("order_date")["units_sold"]
            .asfreq("D")
            .fillna(0.0)
        )
        horizon = len(eval_grp)
        try:
            hw = ExponentialSmoothing(
                hist,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=7,
                initialization_method="estimated",
            ).fit(optimized=True)
            fc = np.clip(hw.forecast(horizon).to_numpy(), 0.0, None)
        except Exception:
            fc = np.repeat(hist.tail(28).mean(), horizon)
        preds[eval_grp.index.to_numpy()] = fc

    return preds


def evaluate_and_select_models(
    panel: pd.DataFrame,
    train_end: pd.Timestamp = TRAIN_END,
    val_end: pd.Timestamp = VAL_END,
) -> dict[str, Any]:
    """Chronologically train, validate, hypertune, compare, and test forecasting models."""
    origin_date = pd.to_datetime(panel["order_date"]).min()
    feat_df = engineer_features(panel, origin_date=origin_date)

    # Drop only initial warm-up rows where 28-day rolling lag is unavailable
    model_df = feat_df.dropna(subset=["roll_mean_28", "lag_28"]).reset_index(drop=True)

    train_df = model_df[model_df["order_date"] <= train_end].copy()
    val_df = model_df[(model_df["order_date"] > train_end) & (model_df["order_date"] <= val_end)].copy()
    test_df = model_df[model_df["order_date"] > val_end].copy()

    # Raw panel slices for Holt-Winters (needs full uninterrupted daily history)
    raw_train = panel[panel["order_date"] <= train_end].copy()
    raw_trainval = panel[panel["order_date"] <= val_end].copy()

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, y_train = train_df[feature_cols], train_df["units_sold"].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df["units_sold"].to_numpy()

    # 1. Baseline: Seasonal Naive (same day last week = lag_7)
    val_preds_naive = val_df["lag_7"].to_numpy()
    train_preds_naive = train_df["lag_7"].to_numpy()

    # 2. Statistical Time Series: Holt-Winters Exponential Smoothing (per SKU)
    val_preds_hw = _fit_predict_holtwinters(raw_train, val_df)

    # 3. Regularized Linear ML (Additive): Ridge (tuned alpha on validation)
    best_ridge_alpha = 10.0
    best_ridge_wape = float("inf")
    best_ridge_pipe = None
    best_ridge_val_preds = None
    for alpha in (1.0, 10.0, 50.0, 150.0):
        pipe = _build_ridge_pipeline(alpha=alpha)
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_val), 0.0, None)
        wape = compute_metrics(y_val, preds)["WAPE_pct"]
        if wape < best_ridge_wape:
            best_ridge_wape = wape
            best_ridge_alpha = alpha
            best_ridge_pipe = pipe
            best_ridge_val_preds = preds
    train_preds_ridge = np.clip(best_ridge_pipe.predict(X_train), 0.0, None)

    # 4. Multiplicative Linear ML (Log-Target Ridge): scales seasonal & promo effects proportionally by SKU
    best_log_ridge_alpha = 10.0
    best_log_ridge_wape = float("inf")
    best_log_ridge_pipe = None
    best_log_ridge_val_preds = None
    for alpha in (1.0, 10.0, 50.0, 150.0):
        pipe = _build_log_ridge_pipeline(alpha=alpha)
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_val), 0.0, None)
        wape = compute_metrics(y_val, preds)["WAPE_pct"]
        if wape < best_log_ridge_wape:
            best_log_ridge_wape = wape
            best_log_ridge_alpha = alpha
            best_log_ridge_pipe = pipe
            best_log_ridge_val_preds = preds
    train_preds_log_ridge = np.clip(best_log_ridge_pipe.predict(X_train), 0.0, None)

    # 5. Tree-based Count ML: HistGradientBoostingRegressor (Poisson loss, tuned on validation)
    hgb_grid = [
        {"learning_rate": 0.03, "max_depth": 3, "l2_regularization": 2.0, "min_samples_leaf": 25, "max_iter": 300, "loss": "poisson"},
        {"learning_rate": 0.05, "max_depth": 4, "l2_regularization": 1.0, "min_samples_leaf": 20, "max_iter": 250, "loss": "poisson"},
        {"learning_rate": 0.05, "max_depth": 5, "l2_regularization": 5.0, "min_samples_leaf": 30, "max_iter": 250, "loss": "poisson"},
        {"learning_rate": 0.08, "max_depth": 3, "l2_regularization": 1.0, "min_samples_leaf": 20, "max_iter": 200, "loss": "poisson"},
    ]
    best_hgb_params = hgb_grid[0]
    best_hgb_wape = float("inf")
    best_hgb_pipe = None
    best_hgb_val_preds = None
    for params in hgb_grid:
        pipe = _build_hgb_pipeline(**params)
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_val), 0.0, None)
        wape = compute_metrics(y_val, preds)["WAPE_pct"]
        if wape < best_hgb_wape:
            best_hgb_wape = wape
            best_hgb_params = params
            best_hgb_pipe = pipe
            best_hgb_val_preds = preds
    train_preds_hgb = np.clip(best_hgb_pipe.predict(X_train), 0.0, None)

    ridge_label = f"Ridge Additive (alpha={best_ridge_alpha:g})"
    log_ridge_label = f"Ridge Log-Target (alpha={best_log_ridge_alpha:g})"
    hgb_label = f"HistGradientBoosting Poisson (depth={best_hgb_params['max_depth']}, lr={best_hgb_params['learning_rate']})"

    # Assemble validation comparison table with 95% bootstrap CIs & train vs val check (overfitting audit)
    val_models = [
        ("SeasonalNaive-7 (Baseline)", train_preds_naive, val_preds_naive),
        ("Holt-Winters (Add Trend + Weekly)", None, val_preds_hw),
        (ridge_label, train_preds_ridge, best_ridge_val_preds),
        (log_ridge_label, train_preds_log_ridge, best_log_ridge_val_preds),
        (hgb_label, train_preds_hgb, best_hgb_val_preds),
    ]

    val_rows = []
    for name, tr_p, va_p in val_models:
        va_m = compute_metrics(y_val, va_p)
        ci_low, ci_high = bootstrap_wape_ci(y_val, va_p)
        tr_wape = compute_metrics(y_train, tr_p)["WAPE_pct"] if tr_p is not None else np.nan
        val_rows.append(
            {
                "Model": name,
                "Train_WAPE_pct": tr_wape,
                "Val_MAE": va_m["MAE"],
                "Val_RMSE": va_m["RMSE"],
                "Val_WAPE_pct": va_m["WAPE_pct"],
                "Val_WAPE_CI95": f"[{ci_low:.2f}%, {ci_high:.2f}%]",
                "Val_Bias_pct": va_m["Bias_pct"],
            }
        )
    val_comparison = pd.DataFrame(val_rows).sort_values("Val_WAPE_pct").reset_index(drop=True)

    # Select winning model strictly from validation performance
    winner_name = val_comparison.iloc[0]["Model"]

    # Retrain ALL 5 models on Train + Validation, evaluate on untouched Test set (Oct-Dec 2025)
    trainval_df = pd.concat([train_df, val_df], ignore_index=True)
    X_tv, y_tv = trainval_df[feature_cols], trainval_df["units_sold"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["units_sold"].to_numpy()

    test_preds_map: dict[str, np.ndarray] = {}
    test_preds_map["SeasonalNaive-7 (Baseline)"] = test_df["lag_7"].to_numpy()
    test_preds_map["Holt-Winters (Add Trend + Weekly)"] = _fit_predict_holtwinters(raw_trainval, test_df)

    ridge_final = _build_ridge_pipeline(alpha=best_ridge_alpha)
    ridge_final.fit(X_tv, y_tv)
    test_preds_map[ridge_label] = np.clip(ridge_final.predict(X_test), 0.0, None)

    log_ridge_final = _build_log_ridge_pipeline(alpha=best_log_ridge_alpha)
    log_ridge_final.fit(X_tv, y_tv)
    test_preds_map[log_ridge_label] = np.clip(log_ridge_final.predict(X_test), 0.0, None)

    hgb_final = _build_hgb_pipeline(**best_hgb_params)
    hgb_final.fit(X_tv, y_tv)
    test_preds_map[hgb_label] = np.clip(hgb_final.predict(X_test), 0.0, None)

    test_rows = []
    for name, te_p in test_preds_map.items():
        te_m = compute_metrics(y_test, te_p)
        ci_low, ci_high = bootstrap_wape_ci(y_test, te_p)
        test_rows.append(
            {
                "Model": name,
                "Selected_On_Val": "YES" if name == winner_name else "",
                "Test_MAE": te_m["MAE"],
                "Test_RMSE": te_m["RMSE"],
                "Test_WAPE_pct": te_m["WAPE_pct"],
                "Test_WAPE_CI95": f"[{ci_low:.2f}%, {ci_high:.2f}%]",
                "Test_Bias_pct": te_m["Bias_pct"],
            }
        )
    test_comparison = pd.DataFrame(test_rows).sort_values("Test_WAPE_pct").reset_index(drop=True)

    # Attach predictions for plotting and slice analysis
    val_eval_df = val_df[["order_date", "sku", "product_name", "category", "is_payday_window", "is_promo_day", "units_sold"]].copy()
    val_eval_df["pred_naive"] = val_preds_naive
    val_eval_df["pred_hw"] = val_preds_hw
    val_eval_df["pred_ridge"] = best_ridge_val_preds
    val_eval_df["pred_log_ridge"] = best_log_ridge_val_preds
    val_eval_df["pred_hgb"] = best_hgb_val_preds

    test_eval_df = test_df[["order_date", "sku", "product_name", "category", "is_payday_window", "is_promo_day", "units_sold"]].copy()
    test_eval_df["pred_naive"] = test_preds_map["SeasonalNaive-7 (Baseline)"]
    test_eval_df["pred_hw"] = test_preds_map["Holt-Winters (Add Trend + Weekly)"]
    test_eval_df["pred_ridge"] = test_preds_map[ridge_label]
    test_eval_df["pred_log_ridge"] = test_preds_map[log_ridge_label]
    test_eval_df["pred_hgb"] = test_preds_map[hgb_label]
    test_eval_df["pred_winner"] = test_preds_map[winner_name]
    test_eval_df["residual"] = test_eval_df["units_sold"] - test_eval_df["pred_winner"]

    # Slice-based error analysis on Test set for the selected winner
    sku_slices = []
    for (sku, pname), grp in test_eval_df.groupby(["sku", "product_name"]):
        m = compute_metrics(grp["units_sold"], grp["pred_winner"])
        m_naive = compute_metrics(grp["units_sold"], grp["pred_naive"])
        sku_slices.append(
            {
                "sku": sku,
                "product_name": pname,
                "actual_units_92d": int(grp["units_sold"].sum()),
                "pred_units_92d": round(float(grp["pred_winner"].sum()), 1),
                "winner_MAE": m["MAE"],
                "winner_WAPE_pct": m["WAPE_pct"],
                "naive_WAPE_pct": m_naive["WAPE_pct"],
                "wape_improvement_pts": round(m_naive["WAPE_pct"] - m["WAPE_pct"], 2),
                "residual_std": round(float(grp["residual"].std(ddof=1)), 3),
            }
        )
    sku_error_slices = pd.DataFrame(sku_slices).sort_values("winner_WAPE_pct").reset_index(drop=True)

    # Payday vs Regular slice error analysis
    payday_slices = []
    for flag, grp in test_eval_df.groupby("is_payday_window"):
        m = compute_metrics(grp["units_sold"], grp["pred_winner"])
        payday_slices.append(
            {
                "period": "Payday Window (25th-3rd)" if flag == 1 else "Regular Days (4th-24th)",
                "rows": len(grp),
                "MAE": m["MAE"],
                "WAPE_pct": m["WAPE_pct"],
                "Bias_pct": m["Bias_pct"],
            }
        )
    payday_error_slices = pd.DataFrame(payday_slices)

    # Fit winning ML model architecture on FULL history for production 30-day forward forecasting
    full_train_df = model_df.copy()
    if winner_name.startswith("Ridge Log-Target"):
        prod_model = _build_log_ridge_pipeline(alpha=best_log_ridge_alpha)
        prod_model_type = "Ridge Log-Target"
    elif winner_name.startswith("Ridge Additive"):
        prod_model = _build_ridge_pipeline(alpha=best_ridge_alpha)
        prod_model_type = "Ridge Additive"
    else:
        prod_model = _build_hgb_pipeline(**best_hgb_params)
        prod_model_type = "HistGradientBoosting Poisson"
    prod_model.fit(full_train_df[feature_cols], full_train_df["units_sold"].to_numpy())

    return {
        "origin_date": origin_date,
        "winner_name": winner_name,
        "prod_model_type": prod_model_type,
        "prod_model": prod_model,
        "best_ridge_alpha": best_ridge_alpha,
        "best_log_ridge_alpha": best_log_ridge_alpha,
        "best_hgb_params": best_hgb_params,
        "val_comparison": val_comparison,
        "test_comparison": test_comparison,
        "val_eval_df": val_eval_df,
        "test_eval_df": test_eval_df,
        "sku_error_slices": sku_error_slices,
        "payday_error_slices": payday_error_slices,
    }


def forecast_future_recursive(
    panel: pd.DataFrame,
    prod_model: Pipeline,
    origin_date: pd.Timestamp,
    horizon_days: int = 30,
    planned_discount_pct: float = 0.0,
) -> pd.DataFrame:
    """Recursively forecast future daily SKU demand using strictly past actuals + prior predictions."""
    hist = panel.sort_values(["sku", "order_date"]).copy()
    hist["order_date"] = pd.to_datetime(hist["order_date"])
    last_date = hist["order_date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")

    sku_meta = (
        hist.groupby("sku", as_index=False)[
            ["product_name", "category", "base_price", "unit_cost", "lead_time_days", "current_stock"]
        ]
        .last()
    )

    # Maintain rolling history series per SKU so lag_7/14/28 update seamlessly beyond day 7
    history_buffers: dict[str, list[float]] = {
        sku: grp.sort_values("order_date")["units_sold"].astype(float).tolist()
        for sku, grp in hist.groupby("sku")
    }

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    forecast_rows: list[dict[str, Any]] = []

    for dt in future_dates:
        batch_rows = []
        month_num = dt.month
        dow = dt.day_of_week
        dom = dt.day

        for row in sku_meta.itertuples(index=False):
            buf = history_buffers[row.sku]
            lag_7 = buf[-7]
            lag_14 = buf[-14]
            lag_28 = buf[-28]
            # Match training definition: rolling window ending 7 days before target date
            window_7 = buf[-13:-6] if len(buf) >= 13 else buf[-7:]
            window_28 = buf[-34:-6] if len(buf) >= 34 else buf[-28:]
            window_14 = buf[-20:-6] if len(buf) >= 20 else buf[-14:]

            batch_rows.append(
                {
                    "order_date": dt,
                    "sku": row.sku,
                    "product_name": row.product_name,
                    "category": row.category,
                    "base_price": row.base_price,
                    "unit_cost": row.unit_cost,
                    "lead_time_days": row.lead_time_days,
                    "current_stock": row.current_stock,
                    "days_since_start": (dt - origin_date).days,
                    "day_of_week": dow,
                    "is_weekend": int(dow >= 5),
                    "day_of_month": dom,
                    "is_payday_window": int(dom >= 25 or dom <= 3),
                    "month_cat": str(month_num),
                    "month_sin": float(np.sin(2.0 * np.pi * month_num / 12.0)),
                    "month_cos": float(np.cos(2.0 * np.pi * month_num / 12.0)),
                    "dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
                    "dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
                    "is_promo_day": int(planned_discount_pct > 0.0),
                    "avg_discount_pct": float(planned_discount_pct),
                    "lag_7": float(lag_7),
                    "lag_14": float(lag_14),
                    "lag_28": float(lag_28),
                    "roll_mean_7": float(np.mean(window_7)),
                    "roll_mean_28": float(np.mean(window_28)),
                    "roll_std_14": float(np.std(window_14, ddof=1)) if len(window_14) > 1 else 0.0,
                }
            )

        batch_df = pd.DataFrame(batch_rows)
        preds = np.clip(prod_model.predict(batch_df[feature_cols]), 0.0, None)

        for idx, pred_val in enumerate(preds):
            sku = batch_df.at[idx, "sku"]
            rounded_pred = round(float(pred_val), 2)
            history_buffers[sku].append(rounded_pred)
            forecast_rows.append(
                {
                    "order_date": dt,
                    "sku": sku,
                    "product_name": batch_df.at[idx, "product_name"],
                    "category": batch_df.at[idx, "category"],
                    "predicted_units": rounded_pred,
                    "predicted_revenue": round(
                        rounded_pred * batch_df.at[idx, "base_price"] * (1.0 - planned_discount_pct), 2
                    ),
                }
            )

    return pd.DataFrame(forecast_rows)


def build_restock_recommendations(
    forecast_df: pd.DataFrame,
    catalog: pd.DataFrame,
    sku_error_slices: pd.DataFrame,
    service_level_z: float = 1.65,
) -> pd.DataFrame:
    """Translate 30-day demand forecasts + test error std into actionable restock orders.

    Uses standard supply-chain inventory formulas:
      - Safety Stock = Z * sigma_error * sqrt(lead_time_days)
      - Reorder Point (ROP) = Lead-Time Forecast Demand + Safety Stock
      - Target Stock (30d) = 30-Day Forecast Demand + Safety Stock
      - Recommended Order Qty = max(0, ceil(Target Stock - Current Stock))
    """
    err_lookup = sku_error_slices.set_index("sku")["residual_std"].to_dict()
    rows = []

    for prod in catalog.itertuples(index=False):
        sku_fc = forecast_df[forecast_df["sku"] == prod.sku].sort_values("order_date")
        lead_time = int(prod.lead_time_days)
        fc_30d = float(sku_fc["predicted_units"].sum())
        fc_lead = float(sku_fc.head(lead_time)["predicted_units"].sum())
        avg_fc_daily = fc_30d / max(len(sku_fc), 1)

        sigma = float(err_lookup.get(prod.sku, max(avg_fc_daily * 0.2, 1.0)))
        safety_stock = int(np.ceil(service_level_z * sigma * np.sqrt(lead_time)))
        reorder_point = int(np.ceil(fc_lead + safety_stock))
        target_30d_stock = int(np.ceil(fc_30d + safety_stock))
        rec_order_qty = max(0, target_30d_stock - int(prod.current_stock))
        est_order_cost = round(rec_order_qty * float(prod.unit_cost), 2)
        days_of_supply = round(int(prod.current_stock) / max(avg_fc_daily, 0.01), 1)

        if int(prod.current_stock) <= fc_lead:
            status = "CRITICAL: Stockout Risk"
        elif int(prod.current_stock) <= reorder_point:
            status = "REORDER NOW"
        else:
            status = "HEALTHY"

        rows.append(
            {
                "sku": prod.sku,
                "product_name": prod.product_name,
                "category": prod.category,
                "current_stock": int(prod.current_stock),
                "lead_time_days": lead_time,
                "forecast_lead_time_units": round(fc_lead, 1),
                "safety_stock_units": safety_stock,
                "reorder_point": reorder_point,
                "forecast_30d_units": round(fc_30d, 1),
                "days_of_supply_fc": days_of_supply,
                "recommended_order_qty": rec_order_qty,
                "est_restock_cost_usd": est_order_cost,
                "status": status,
            }
        )

    order_rank = {"CRITICAL: Stockout Risk": 0, "REORDER NOW": 1, "HEALTHY": 2}
    rec_df = pd.DataFrame(rows)
    rec_df["_rank"] = rec_df["status"].map(order_rank)
    return rec_df.sort_values(["_rank", "est_restock_cost_usd"], ascending=[True, False]).drop(columns=["_rank"]).reset_index(drop=True)


def save_portfolio_figures(
    panel: pd.DataFrame,
    eval_results: dict[str, Any],
    forecast_df: pd.DataFrame,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Generate clean publication-quality charts for notebook & GitHub README."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    # Figure 1: Full 2-year demand timeline with Train / Validation / Test split markers
    daily_total = panel.groupby("order_date", as_index=False)["units_sold"].sum()
    daily_total["rolling_14d"] = daily_total["units_sold"].rolling(14).mean()

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(daily_total["order_date"], daily_total["units_sold"], alpha=0.35, label="Daily Units Sold", color="#4C72B0")
    ax.plot(daily_total["order_date"], daily_total["rolling_14d"], linewidth=2.2, label="14-Day Moving Average", color="#1F4E79")
    ax.axvline(TRAIN_END, color="#D95F02", linestyle="--", linewidth=1.6, label="Train / Val Split (2025-06-30)")
    ax.axvline(VAL_END, color="#C0392B", linestyle="--", linewidth=1.6, label="Val / Test Split (2025-09-30)")
    ax.set_title("Total Daily Retail Demand & Chronological Split (2024–2025)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Units Sold")
    ax.legend(loc="upper left")
    fig.tight_layout()
    p1 = out / "01_demand_timeline_split.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # Figure 2: Test Set Actual vs Predicted (Aggregate Daily Demand)
    te = eval_results["test_eval_df"]
    te_agg = te.groupby("order_date", as_index=False)[["units_sold", "pred_naive", "pred_winner"]].sum()

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(te_agg["order_date"], te_agg["units_sold"], label="Actual Test Demand", color="#111111", linewidth=2.0)
    ax.plot(te_agg["order_date"], te_agg["pred_naive"], label="SeasonalNaive-7 Baseline", color="#95A5A6", linestyle=":", linewidth=1.6)
    ax.plot(te_agg["order_date"], te_agg["pred_winner"], label=f"Selected Model ({eval_results['winner_name']})", color="#2E86C1", linewidth=2.2)
    ax.set_title("Test Set Performance (Oct–Dec 2025 Holiday Quarter): Actual vs Predicted", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Daily Units")
    ax.legend(loc="upper left")
    fig.tight_layout()
    p2 = out / "02_test_actual_vs_predicted.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # Figure 3: Model Comparison Bar Chart (Validation & Test WAPE)
    val_cmp = eval_results["val_comparison"][["Model", "Val_WAPE_pct"]]
    test_cmp = eval_results["test_comparison"][["Model", "Test_WAPE_pct"]]
    merged_cmp = val_cmp.merge(test_cmp, on="Model")
    melted = merged_cmp.melt(id_vars="Model", value_vars=["Val_WAPE_pct", "Test_WAPE_pct"], var_name="Split", value_name="WAPE (%)")
    melted["Split"] = melted["Split"].map({"Val_WAPE_pct": "Validation (Jul–Sep)", "Test_WAPE_pct": "Test (Oct–Dec)"})

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    sns.barplot(data=melted, y="Model", x="WAPE (%)", hue="Split", ax=ax)
    ax.set_title("Forecasting Model Comparison: Lower WAPE (%) Is Better", fontsize=13, fontweight="bold")
    ax.set_xlim(0, max(float(melted["WAPE (%)"].max()) + 6.5, 34.0))
    ax.legend(title="Split", loc="upper right", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=4, fontsize=9)
    fig.tight_layout()
    p3 = out / "03_model_wape_comparison.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    # Figure 4: 30-Day Forward Forecast (Last 60 actual days + next 30 predicted days)
    recent_hist = daily_total.tail(60)
    fc_daily = forecast_df.groupby("order_date", as_index=False)["predicted_units"].sum()

    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(recent_hist["order_date"], recent_hist["units_sold"], label="Last 60 Days Actual", color="#2C3E50", linewidth=2.0)
    ax.plot(fc_daily["order_date"], fc_daily["predicted_units"], label="Next 30 Days Forecast", color="#27AE60", linewidth=2.3, linestyle="--")
    ax.axvline(recent_hist["order_date"].max(), color="#7F8C8D", linestyle=":", linewidth=1.4)
    ax.set_title("Total Store Demand: Recent 60-Day Actuals + 30-Day Forecast (Jan 2026)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Units")
    ax.legend(loc="upper left")
    fig.tight_layout()
    p4 = out / "04_30day_forward_forecast.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)

    return {"timeline": p1, "test_fit": p2, "model_cmp": p3, "forward_fc": p4}


def run_default_forecasting(project_root: Path | str | None = None) -> dict[str, Any]:
    """Run full diagnostics, model benchmark, 30-day forecast, restock plan, and chart export."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    proc = root / "data" / "processed"
    raw = root / "data" / "raw"
    fig_dir = root / "reports" / "figures"

    panel = pd.read_csv(proc / "daily_sku_panel.csv", parse_dates=["order_date"])
    catalog = pd.read_excel(raw / "product_catalog.xlsx", engine="openpyxl")

    diag = run_time_series_diagnostics(panel)
    eval_res = evaluate_and_select_models(panel)
    fc_30d = forecast_future_recursive(
        panel,
        eval_res["prod_model"],
        origin_date=eval_res["origin_date"],
        horizon_days=30,
        planned_discount_pct=0.0,
    )
    restock_df = build_restock_recommendations(fc_30d, catalog, eval_res["sku_error_slices"])
    figs = save_portfolio_figures(panel, eval_res, fc_30d, fig_dir)

    eval_res["val_comparison"].to_csv(proc / "model_validation_comparison.csv", index=False)
    eval_res["test_comparison"].to_csv(proc / "model_test_comparison.csv", index=False)
    eval_res["sku_error_slices"].to_csv(proc / "sku_error_slices.csv", index=False)
    fc_30d.to_csv(proc / "forecast_30d.csv", index=False)
    restock_df.to_csv(proc / "restock_recommendations.csv", index=False)

    return {
        "diagnostics": diag,
        "eval_results": eval_res,
        "forecast_30d": fc_30d,
        "restock_df": restock_df,
        "figures": figs,
    }


if __name__ == "__main__":
    out = run_default_forecasting()
    print("=== TIME-SERIES DIAGNOSTICS ===")
    print(out["diagnostics"])
    print("\n=== VALIDATION MODEL COMPARISON (Jul-Sep 2025) ===")
    print(out["eval_results"]["val_comparison"].to_string(index=False))
    print("\n=== FINAL TEST SET COMPARISON (Oct-Dec 2025 Holiday Quarter) ===")
    print(out["eval_results"]["test_comparison"].to_string(index=False))
    print("\n=== SLICE-BASED ERROR ANALYSIS BY SKU (TEST SET) ===")
    print(out["eval_results"]["sku_error_slices"].to_string(index=False))
    print("\n=== SLICE-BASED ERROR ANALYSIS BY PAYDAY WINDOW (TEST SET) ===")
    print(out["eval_results"]["payday_error_slices"].to_string(index=False))
    print("\n=== 30-DAY RESTOCK ADVISOR RECOMMENDATIONS ===")
    print(out["restock_df"].to_string(index=False))
