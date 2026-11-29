"""Generate realistic, messy multi-channel retail Excel datasets.

This module simulates a specialty coffee & pantry retail SME operating across
three sales channels (Web Store, Marketplace, Retail POS) over 2 full years
(2024-01-01 to 2025-12-31).

Why generate realistic messy files?
1. Demonstrates real-world multi-source Excel consolidation (different column
   names, top banner rows, mixed date/currency formats, duplicates, typos).
2. Embeds genuine time-series patterns (upward trend, day-of-week effects,
   payday spikes, holiday seasonality, promo elasticity) so forecasting models
   have meaningful signal to learn and evaluate.
3. 100% deterministic (seeded) and free of client NDA/privacy issues.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd


@dataclass(frozen=True)
class ProductSpec:
    sku: str
    product_name: str
    category: str
    base_price: float
    unit_cost: float
    lead_time_days: int
    base_daily_demand: float
    current_stock: int


PRODUCTS: list[ProductSpec] = [
    ProductSpec("SKU-101", "Arabica Single Origin 250g", "Coffee Beans", 14.50, 7.20, 5, 18.0, 140),
    ProductSpec("SKU-102", "House Espresso Blend 500g", "Coffee Beans", 24.00, 11.50, 5, 14.0, 95),
    ProductSpec("SKU-103", "Ceremonial Matcha 100g", "Tea & Matcha", 18.00, 8.80, 7, 10.0, 85),
    ProductSpec("SKU-104", "Chamomile Loose Leaf 150g", "Tea & Matcha", 12.00, 5.00, 7, 8.0, 70),
    ProductSpec("SKU-105", "Pour-Over Dripper V60", "Brewing Gear", 28.00, 13.00, 10, 4.5, 55),
    ProductSpec("SKU-106", "Paper Coffee Filter 100pk", "Brewing Gear", 6.50, 2.20, 4, 22.0, 180),
    ProductSpec("SKU-107", "Oat Milk Barista 1L", "Pantry", 4.80, 2.40, 3, 28.0, 160),
    ProductSpec("SKU-108", "Madagascar Vanilla Syrup 750ml", "Pantry", 11.50, 4.50, 4, 9.5, 90),
]

CHANNELS = ("Web Store", "Marketplace", "Retail POS")
CHANNEL_SHARES = {"Web Store": 0.34, "Marketplace": 0.41, "Retail POS": 0.25}


def _seasonal_multiplier(date: pd.Timestamp, channel: str) -> float:
    """Compute realistic temporal demand multiplier for a given date & channel."""
    # Linear YoY growth (~22% over 2 years)
    days_since_start = (date - pd.Timestamp("2024-01-01")).days
    trend = 1.0 + 0.22 * (days_since_start / 730.0)

    # Day-of-week seasonality (channel-specific)
    dow = date.day_of_week  # 0=Mon .. 6=Sun
    if channel == "Retail POS":
        dow_factors = [0.82, 0.85, 0.90, 0.96, 1.18, 1.38, 1.28]
    elif channel == "Marketplace":
        dow_factors = [1.14, 1.10, 1.05, 1.00, 0.95, 0.88, 0.92]
    else:  # Web Store
        dow_factors = [1.02, 0.98, 1.00, 1.04, 1.10, 1.08, 1.05]
    dow_mult = dow_factors[dow]

    # Monthly payday boost (25th through 3rd)
    payday_mult = 1.18 if (date.day >= 25 or date.day <= 3) else 0.96

    # Annual seasonality (Nov-Dec holiday peak, mild mid-year bump, soft Feb)
    month_factors = {
        1: 0.95,
        2: 0.88,
        3: 0.96,
        4: 1.00,
        5: 1.03,
        6: 1.05,
        7: 1.02,
        8: 0.94,
        9: 0.99,
        10: 1.06,
        11: 1.24,
        12: 1.38,
    }
    month_mult = month_factors[date.month]

    return trend * dow_mult * payday_mult * month_mult


def _build_clean_transactions(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate underlying ground-truth transactions and product catalog."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")

    catalog_df = pd.DataFrame([p.__dict__ for p in PRODUCTS]).drop(columns=["base_daily_demand"])

    records: list[dict] = []
    order_counter = 100001

    for date in dates:
        # Occasional store-wide promo events (payday weekend or double-date like 11.11 / 12.12)
        is_double_date = date.month == date.day and date.month >= 6
        is_promo_day = is_double_date or (rng.random() < 0.08)

        for channel in CHANNELS:
            ch_share = CHANNEL_SHARES[channel]
            mult = _seasonal_multiplier(date, channel)

            for prod in PRODUCTS:
                discount_pct = 0.0
                promo_lift = 1.0
                if is_promo_day and rng.random() < 0.65:
                    discount_pct = float(rng.choice([0.10, 0.15, 0.20]))
                    promo_lift = 1.0 + discount_pct * 2.2

                expected_units = prod.base_daily_demand * ch_share * mult * promo_lift
                # Daily units drawn from Poisson with realistic dispersion
                total_units = int(rng.poisson(max(expected_units, 0.2)))
                if total_units == 0:
                    continue

                # Split daily volume into 1-3 realistic order lines
                n_orders = min(total_units, int(rng.integers(1, 4)))
                splits = rng.multinomial(total_units, [1.0 / n_orders] * n_orders)

                unit_price = round(prod.base_price * (1.0 - discount_pct), 2)
                for qty in splits:
                    if qty <= 0:
                        continue
                    order_counter += 1
                    records.append(
                        {
                            "order_id": f"ORD-{order_counter}",
                            "order_date": date,
                            "channel": channel,
                            "sku": prod.sku,
                            "product_name": prod.product_name,
                            "category": prod.category,
                            "quantity": int(qty),
                            "unit_price": unit_price,
                            "discount_pct": discount_pct,
                        }
                    )

    tx_df = pd.DataFrame(records)
    return tx_df, catalog_df


def _inject_messiness(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Inject realistic spreadsheet errors found in SME business exports."""
    rng = np.random.default_rng(seed)
    messy = df.copy()
    n = len(messy)

    # Convert columns to object where we will inject string formatting chaos
    messy["order_date"] = messy["order_date"].dt.strftime("%Y-%m-%d").astype(object)
    messy["unit_price"] = messy["unit_price"].astype(object)
    messy["quantity"] = messy["quantity"].astype(object)

    # 1. Mixed date formats (~5%)
    date_idx = rng.choice(n, size=max(1, int(n * 0.05)), replace=False)
    parsed_dates = pd.to_datetime(messy.loc[date_idx, "order_date"])
    for idx, dt in zip(date_idx, parsed_dates):
        fmt_choice = int(rng.integers(0, 3))
        if fmt_choice == 0:
            messy.at[idx, "order_date"] = dt.strftime("%d/%m/%Y")
        elif fmt_choice == 1:
            messy.at[idx, "order_date"] = dt.strftime("%b %d, %Y")
        else:
            messy.at[idx, "order_date"] = dt.strftime("%Y.%m.%d")

    # 2. Dirty currency formatting (~4%)
    price_idx = rng.choice(n, size=max(1, int(n * 0.04)), replace=False)
    for idx in price_idx:
        val = float(messy.at[idx, "unit_price"])
        style = int(rng.integers(0, 3))
        if style == 0:
            messy.at[idx, "unit_price"] = f"${val:.2f}"
        elif style == 1:
            messy.at[idx, "unit_price"] = f"USD {val:.2f}"
        else:
            messy.at[idx, "unit_price"] = f"{val:.2f}".replace(".", ",")

    # 3. Inconsistent SKU / category casing & trailing whitespace (~4%)
    text_idx = rng.choice(n, size=max(1, int(n * 0.04)), replace=False)
    for idx in text_idx:
        choice = int(rng.integers(0, 3))
        if choice == 0:
            messy.at[idx, "sku"] = f" {str(messy.at[idx, 'sku']).lower()} "
        elif choice == 1:
            messy.at[idx, "category"] = f"  {str(messy.at[idx, 'category']).lower()}  "
        else:
            messy.at[idx, "category"] = str(messy.at[idx, "category"]).replace(" & ", "_and_")

    # 4. Missing values: missing unit_price (~2%), missing quantity (~0.8%), missing date (~0.4%)
    miss_price_idx = rng.choice(n, size=max(1, int(n * 0.02)), replace=False)
    messy.loc[miss_price_idx, "unit_price"] = None

    miss_qty_idx = rng.choice(n, size=max(1, int(n * 0.008)), replace=False)
    messy.loc[miss_qty_idx, "quantity"] = None

    miss_date_idx = rng.choice(n, size=max(1, int(n * 0.004)), replace=False)
    messy.loc[miss_date_idx, "order_date"] = None

    # 5. Customer returns (negative quantity, ~1.2%)
    valid_qty_candidates = messy.index[messy["quantity"].notna()].to_numpy()
    return_idx = rng.choice(valid_qty_candidates, size=max(1, int(n * 0.012)), replace=False)
    for idx in return_idx:
        messy.at[idx, "quantity"] = -int(rng.integers(1, 3))

    # 6. Extreme typo / corrupted outliers (~0.15%)
    outlier_idx = rng.choice(valid_qty_candidates, size=max(2, int(n * 0.0015)), replace=False)
    for idx in outlier_idx:
        messy.at[idx, "quantity"] = int(rng.choice([999, 5000]))

    # 7. Exact duplicate rows (~2.5%)
    dup_sample = messy.sample(frac=0.025, random_state=seed)
    messy = pd.concat([messy, dup_sample], ignore_index=True)

    # Shuffle slightly so duplicates are not trivially adjacent
    messy = messy.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    return messy


def _write_retail_pos_with_banner(df: pd.DataFrame, path: Path) -> None:
    """Write Excel file with 2 realistic banner/metadata rows above the header."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "POS_Export"
    ws.append(["ACME COFFEE & PANTRY - RETAIL POS TRANSACTION EXPORT"])
    ws.append(["Generated by Store Register v2.4 | Currency: USD | Confidential"])
    ws.append([])  # Blank row 3
    ws.append(list(df.columns))
    for row in df.itertuples(index=False, name=None):
        ws.append(list(row))
    wb.save(path)


def generate_all(output_dir: Path | str = "data/raw", seed: int = 42) -> dict[str, Path]:
    """Generate messy multi-channel Excel files and product catalog."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tx_df, catalog_df = _build_clean_transactions(seed=seed)

    # Save master product catalog
    catalog_path = out / "product_catalog.xlsx"
    catalog_df.to_excel(catalog_path, index=False, sheet_name="Catalog")

    # Channel 1: Web Store (standard column names)
    web_df = _inject_messiness(
        tx_df[tx_df["channel"] == "Web Store"].drop(columns=["channel"]).reset_index(drop=True),
        seed=seed + 10,
    )
    web_df = web_df.rename(
        columns={
            "order_id": "Order ID",
            "order_date": "Order Date",
            "sku": "SKU",
            "product_name": "Product Name",
            "category": "Category",
            "quantity": "Quantity",
            "unit_price": "Unit Price",
            "discount_pct": "Discount",
        }
    )
    web_path = out / "sales_web_store.xlsx"
    web_df.to_excel(web_path, index=False, sheet_name="WebOrders")

    # Channel 2: Marketplace (different column aliases)
    mkt_df = _inject_messiness(
        tx_df[tx_df["channel"] == "Marketplace"].drop(columns=["channel"]).reset_index(drop=True),
        seed=seed + 20,
    )
    mkt_df = mkt_df.rename(
        columns={
            "order_id": "tx_code",
            "order_date": "transaction_date",
            "sku": "item_sku",
            "product_name": "item_title",
            "category": "item_category",
            "quantity": "units_sold",
            "unit_price": "selling_price",
            "discount_pct": "promo_rate",
        }
    )
    mkt_path = out / "sales_marketplace.xlsx"
    mkt_df.to_excel(mkt_path, index=False, sheet_name="MarketplaceSales")

    # Channel 3: Retail POS (another alias set + messy top banner rows)
    pos_df = _inject_messiness(
        tx_df[tx_df["channel"] == "Retail POS"].drop(columns=["channel"]).reset_index(drop=True),
        seed=seed + 30,
    )
    pos_df = pos_df.rename(
        columns={
            "order_id": "Receipt_No",
            "order_date": "Date",
            "sku": "Product_Code",
            "product_name": "Item",
            "category": "Dept",
            "quantity": "Qty",
            "unit_price": "Price_USD",
            "discount_pct": "Disc_Pct",
        }
    )
    pos_path = out / "sales_retail_pos.xlsx"
    _write_retail_pos_with_banner(pos_df, pos_path)

    return {
        "catalog": catalog_path,
        "web_store": web_path,
        "marketplace": mkt_path,
        "retail_pos": pos_path,
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    paths = generate_all(project_root / "data" / "raw")
    print("Generated realistic messy raw Excel datasets:")
    for name, path in paths.items():
        print(f"  - {name:12s}: {path}")
