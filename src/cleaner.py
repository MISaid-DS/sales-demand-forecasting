"""Automated multi-channel Excel/CSV sales cleaner and data quality auditor.

Handles real-world SME spreadsheet issues automatically:
- Leading banner/title rows before the true table header
- Inconsistent column names across channels (Web, Marketplace, POS)
- Mixed date formats (ISO, DD/MM/YYYY, Mon DD YYYY, YYYY.MM.DD)
- Dirty currency strings ("$14.50", "USD 14.50", "14,50", "Rp 45.000")
- Inconsistent casing and whitespace in SKU/category fields
- Exact duplicates, missing values (contextual imputation vs quarantine)
- Separation of customer returns (negative qty) and corrupted typo outliers
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import re
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

# Canonical schema aliases (lowercase, stripped, normalized keys)
COLUMN_ALIASES: dict[str, str] = {
    # order_id
    "order id": "order_id",
    "order_id": "order_id",
    "tx_code": "order_id",
    "receipt_no": "order_id",
    "invoice_id": "order_id",
    "transaction_id": "order_id",
    # order_date
    "order date": "order_date",
    "order_date": "order_date",
    "transaction_date": "order_date",
    "date": "order_date",
    "sale_date": "order_date",
    # channel
    "channel": "channel",
    "sales_channel": "channel",
    "source": "channel",
    # sku
    "sku": "sku",
    "item_sku": "sku",
    "product_code": "sku",
    "product_id": "sku",
    # product_name
    "product name": "product_name",
    "product_name": "product_name",
    "item_title": "product_name",
    "item": "product_name",
    # category
    "category": "category",
    "item_category": "category",
    "dept": "category",
    "department": "category",
    # quantity
    "quantity": "quantity",
    "units_sold": "quantity",
    "qty": "quantity",
    "units": "quantity",
    # unit_price
    "unit price": "unit_price",
    "unit_price": "unit_price",
    "selling_price": "unit_price",
    "price_usd": "unit_price",
    "price": "unit_price",
    # discount_pct
    "discount": "discount_pct",
    "discount_pct": "discount_pct",
    "promo_rate": "discount_pct",
    "disc_pct": "discount_pct",
}

REQUIRED_COLUMNS = {"order_id", "order_date", "sku", "quantity", "unit_price"}


@dataclass
class DataQualityReport:
    """Tracks every cleaning action for transparent client & stakeholder auditing."""

    files_processed: int = 0
    raw_rows_total: int = 0
    banner_rows_skipped: int = 0
    exact_duplicates_removed: int = 0
    non_iso_dates_standardized: int = 0
    currency_strings_repaired: int = 0
    text_fields_standardized: int = 0
    missing_prices_imputed: int = 0
    returns_separated: int = 0
    missing_date_quarantined: int = 0
    missing_quantity_quarantined: int = 0
    extreme_outliers_quarantined: int = 0
    invalid_price_quarantined: int = 0
    clean_sales_rows: int = 0
    file_details: list[dict[str, Any]] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        rows = [
            ("Files Processed", self.files_processed, "Raw Excel/CSV sources consolidated"),
            ("Raw Transaction Rows", self.raw_rows_total, "Total rows ingested before cleaning"),
            ("Header Banner Rows Skipped", self.banner_rows_skipped, "Title/blank metadata rows auto-skipped"),
            ("Duplicate Rows Removed", self.exact_duplicates_removed, "Exact & duplicate order-line records removed"),
            ("Non-ISO Dates Standardized", self.non_iso_dates_standardized, "Converted DD/MM/YYYY, text, dot dates to ISO"),
            ("Currency Strings Repaired", self.currency_strings_repaired, "Cleaned '$', 'USD', comma-decimal strings"),
            ("SKU/Category Standardized", self.text_fields_standardized, "Trimmed whitespace, fixed casing/typos via catalog"),
            ("Missing Prices Imputed", self.missing_prices_imputed, "Imputed from catalog base_price * (1 - discount)"),
            ("Customer Returns Separated", self.returns_separated, "Negative quantity rows isolated to returns log"),
            ("Quarantined: Missing Date", self.missing_date_quarantined, "Rows with null/unparseable order date"),
            ("Quarantined: Missing Quantity", self.missing_quantity_quarantined, "Rows with null/unparseable quantity"),
            ("Quarantined: Extreme Outliers", self.extreme_outliers_quarantined, "Corrupted volume typos (e.g. qty > max_valid_qty)"),
            ("Quarantined: Invalid Price", self.invalid_price_quarantined, "Rows with <= 0 or unrecoverable unit price"),
            ("Final Clean Sales Rows", self.clean_sales_rows, "Validated positive sales ready for SQL & ML"),
        ]
        return pd.DataFrame(rows, columns=["Metric", "Count", "Notes"])


@dataclass
class CleaningResult:
    clean_sales: pd.DataFrame
    returns: pd.DataFrame
    quarantine: pd.DataFrame
    catalog: pd.DataFrame
    report: DataQualityReport


def _normalize_col_name(col: Any) -> str:
    return re.sub(r"\s+", " ", str(col).strip().lower())


def _infer_channel_from_name(filename: str) -> str:
    stem = Path(filename).stem.lower()
    if "web" in stem:
        return "Web Store"
    if "market" in stem:
        return "Marketplace"
    if "pos" in stem or "retail" in stem or "store" in stem:
        return "Retail POS"
    return Path(filename).stem.replace("_", " ").title()


def _detect_header_row(preview_df: pd.DataFrame) -> int:
    """Detect which row index in the first 10 rows is the true table header."""
    best_row = 0
    best_score = -1

    for idx in range(min(len(preview_df), 10)):
        values = [_normalize_col_name(v) for v in preview_df.iloc[idx].tolist() if pd.notna(v)]
        score = sum(1 for v in values if v in COLUMN_ALIASES)
        if score > best_score:
            best_score = score
            best_row = idx

    return best_row if best_score >= 3 else 0


def read_raw_sales_file(source: Path | str | BytesIO, filename: str | None = None) -> tuple[pd.DataFrame, int, str]:
    """Read an Excel or CSV file, automatically skipping banner/title rows."""
    name = filename or (Path(source).name if isinstance(source, (str, Path)) else "uploaded.xlsx")
    is_csv = name.lower().endswith(".csv")

    if is_csv:
        preview = pd.read_csv(source, header=None, nrows=10)
        header_row = _detect_header_row(preview)
        if isinstance(source, BytesIO):
            source.seek(0)
        df = pd.read_csv(source, header=header_row)
    else:
        preview = pd.read_excel(source, header=None, nrows=10, engine="openpyxl")
        header_row = _detect_header_row(preview)
        if isinstance(source, BytesIO):
            source.seek(0)
        df = pd.read_excel(source, header=header_row, engine="openpyxl")

    # Drop completely empty columns/rows
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    return df, header_row, name


def _harmonize_columns(df: pd.DataFrame, default_channel: str) -> pd.DataFrame:
    renamed = {}
    for col in df.columns:
        norm = _normalize_col_name(col)
        if norm in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[norm]
    out = df.rename(columns=renamed).copy()

    missing_req = REQUIRED_COLUMNS - set(out.columns)
    if missing_req:
        raise ValueError(f"Missing required columns after schema mapping: {sorted(missing_req)}")

    if "channel" not in out.columns:
        out["channel"] = default_channel
    if "discount_pct" not in out.columns:
        out["discount_pct"] = 0.0
    if "product_name" not in out.columns:
        out["product_name"] = None
    if "category" not in out.columns:
        out["category"] = None

    keep_cols = [
        "order_id",
        "order_date",
        "channel",
        "sku",
        "product_name",
        "category",
        "quantity",
        "unit_price",
        "discount_pct",
    ]
    return out[keep_cols]


def _parse_mixed_date(val: Any) -> tuple[pd.Timestamp | pd.NaT, bool]:
    """Parse ISO and non-ISO dates accurately without day/month swapping."""
    if pd.isna(val) or str(val).strip() == "":
        return pd.NaT, False
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(val), False

    text = str(val).strip()
    # Standard ISO YYYY-MM-DD
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2}:\d{2})?", text):
        return pd.to_datetime(text, format="ISO8601", errors="coerce"), False

    # Try explicit non-ISO formats
    for fmt in ("%d/%m/%Y", "%b %d, %Y", "%B %d, %Y", "%Y.%m.%d", "%m/%d/%Y", "%d-%m-%Y"):
        try:
            return pd.to_datetime(text, format=fmt), True
        except ValueError:
            continue

    parsed = pd.to_datetime(text, errors="coerce")
    return parsed, pd.notna(parsed)


def _parse_currency_value(val: Any) -> tuple[float, bool]:
    """Parse numeric or dirty currency strings into float."""
    if pd.isna(val):
        return np.nan, False
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val), False

    raw = str(val).strip()
    if raw == "":
        return np.nan, False

    # Plain numeric string
    if re.fullmatch(r"-?\d+(?:\.\d+)?", raw):
        return float(raw), False

    cleaned = re.sub(r"(?i)(usd|idr|rp|\$|€|£|\s)", "", raw)
    # Comma as decimal separator (e.g. "14,50") when no dot is present
    if "," in cleaned and "." not in cleaned:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            cleaned = cleaned.replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned and "." in cleaned:
        # Decide based on which separator appears last
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")

    try:
        return float(cleaned), True
    except ValueError:
        return np.nan, False


def clean_sales_files(
    sales_sources: list[Path | str | tuple[str, BytesIO]],
    catalog_source: Path | str | BytesIO | None = None,
    max_valid_qty: int = 100,
) -> CleaningResult:
    """Ingest, harmonize, clean, audit, and enrich multi-channel sales files."""
    report = DataQualityReport()

    if catalog_source is not None:
        if isinstance(catalog_source, BytesIO):
            catalog_source.seek(0)
        catalog_df = pd.read_excel(catalog_source, engine="openpyxl")
        catalog_df["sku"] = catalog_df["sku"].astype(str).str.strip().str.upper()
    else:
        catalog_df = pd.DataFrame(
            columns=["sku", "product_name", "category", "base_price", "unit_cost", "lead_time_days", "current_stock"]
        )

    frames: list[pd.DataFrame] = []
    for item in sales_sources:
        if isinstance(item, tuple):
            fname, buf = item
            buf.seek(0)
            raw_df, skipped, name = read_raw_sales_file(buf, filename=fname)
        else:
            raw_df, skipped, name = read_raw_sales_file(item)

        report.files_processed += 1
        report.banner_rows_skipped += skipped
        report.raw_rows_total += len(raw_df)
        report.file_details.append(
            {
                "file": name,
                "raw_rows": len(raw_df),
                "banner_rows_skipped": skipped,
            }
        )

        channel = _infer_channel_from_name(name)
        frames.append(_harmonize_columns(raw_df, default_channel=channel))

    combined = pd.concat(frames, ignore_index=True)

    # 1. Remove exact raw duplicates first, then standardize fields
    before_dedup = len(combined)
    combined = combined.drop_duplicates().reset_index(drop=True)
    exact_dups = before_dedup - len(combined)

    # 2. Standardize order_id & SKU/Category text
    combined["order_id"] = combined["order_id"].astype(str).str.strip().str.upper()
    orig_sku = combined["sku"].astype(str)
    clean_sku = orig_sku.str.strip().str.upper()
    sku_changed = (orig_sku != clean_sku) & combined["sku"].notna()
    combined["sku"] = clean_sku

    orig_cat = combined["category"].astype(str)
    clean_cat = (
        orig_cat.str.strip()
        .str.replace("_and_", " & ", regex=False)
        .str.replace("_", " ", regex=False)
        .str.title()
        .str.replace(" & ", " & ", regex=False)
    )
    cat_changed = (orig_cat != clean_cat) & combined["category"].notna()
    combined["category"] = clean_cat
    report.text_fields_standardized = int(sku_changed.sum() + cat_changed.sum())

    # Deduplicate on order_id + sku + channel after normalizing order_id/sku
    before_key_dedup = len(combined)
    combined = combined.drop_duplicates(subset=["order_id", "sku", "channel"], keep="first").reset_index(drop=True)
    report.exact_duplicates_removed = exact_dups + (before_key_dedup - len(combined))

    # 3. Parse mixed dates
    date_parsed = combined["order_date"].map(_parse_mixed_date)
    combined["order_date"] = pd.to_datetime([x[0] for x in date_parsed])
    report.non_iso_dates_standardized = int(sum(1 for x in date_parsed if x[1]))

    # 4. Parse dirty unit prices & numeric quantities/discounts
    price_parsed = combined["unit_price"].map(_parse_currency_value)
    combined["unit_price"] = pd.to_numeric([x[0] for x in price_parsed], errors="coerce")
    report.currency_strings_repaired = int(sum(1 for x in price_parsed if x[1]))

    combined["quantity"] = pd.to_numeric(combined["quantity"], errors="coerce")
    combined["discount_pct"] = pd.to_numeric(combined["discount_pct"], errors="coerce").fillna(0.0)
    # Normalize discount if expressed as percentage (e.g. 15 -> 0.15)
    combined.loc[combined["discount_pct"] > 1.0, "discount_pct"] = (
        combined.loc[combined["discount_pct"] > 1.0, "discount_pct"] / 100.0
    )

    # 5. Enrich with catalog (authoritative product_name, category, base_price, unit_cost)
    if not catalog_df.empty:
        cat_lookup = catalog_df[["sku", "product_name", "category", "base_price", "unit_cost"]].drop_duplicates("sku")
        combined = combined.merge(cat_lookup, on="sku", how="left", suffixes=("", "_cat"))
        combined["product_name"] = combined["product_name_cat"].combine_first(combined["product_name"])
        combined["category"] = combined["category_cat"].combine_first(combined["category"])
        combined = combined.drop(columns=["product_name_cat", "category_cat"])
    else:
        combined["base_price"] = np.nan
        combined["unit_cost"] = np.nan

    # Contextually impute missing unit_price using catalog base_price * (1 - discount_pct)
    missing_price_mask = combined["unit_price"].isna() & combined["base_price"].notna()
    combined["price_was_imputed"] = missing_price_mask
    combined.loc[missing_price_mask, "unit_price"] = (
        combined.loc[missing_price_mask, "base_price"] * (1.0 - combined.loc[missing_price_mask, "discount_pct"])
    ).round(2)
    report.missing_prices_imputed = int(missing_price_mask.sum())

    # 6. Quarantine invalid rows with explicit reasons
    quarantine_frames: list[pd.DataFrame] = []

    def _quarantine(mask: pd.Series, reason: str) -> int:
        nonlocal combined
        flagged = combined.loc[mask].copy()
        if not flagged.empty:
            flagged["quarantine_reason"] = reason
            quarantine_frames.append(flagged)
            combined = combined.loc[~mask].reset_index(drop=True)
        return len(flagged)

    report.missing_date_quarantined = _quarantine(combined["order_date"].isna(), "missing_or_invalid_date")
    report.missing_quantity_quarantined = _quarantine(combined["quantity"].isna(), "missing_or_invalid_quantity")
    report.invalid_price_quarantined = _quarantine(
        combined["unit_price"].isna() | (combined["unit_price"] <= 0), "missing_or_non_positive_price"
    )
    report.extreme_outliers_quarantined = _quarantine(
        (combined["quantity"] == 0) | (combined["quantity"] > max_valid_qty) | (combined["quantity"] < -max_valid_qty),
        f"extreme_quantity_outlier (|qty| > {max_valid_qty} or qty == 0)",
    )

    # 7. Separate customer returns (negative quantity) from positive sales
    returns_mask = combined["quantity"] < 0
    returns_df = combined.loc[returns_mask].copy().reset_index(drop=True)
    returns_df["quantity"] = returns_df["quantity"].astype(int)
    returns_df["refund_amount"] = (returns_df["quantity"].abs() * returns_df["unit_price"]).round(2)
    report.returns_separated = len(returns_df)

    clean_sales = combined.loc[~returns_mask].copy().reset_index(drop=True)
    clean_sales["quantity"] = clean_sales["quantity"].astype(int)

    # 8. Compute business financial columns
    clean_sales["gross_revenue"] = (clean_sales["quantity"] * clean_sales["unit_price"]).round(2)
    clean_sales["cogs"] = (clean_sales["quantity"] * clean_sales["unit_cost"]).round(2)
    clean_sales["gross_profit"] = (clean_sales["gross_revenue"] - clean_sales["cogs"]).round(2)
    clean_sales["gross_margin_pct"] = np.where(
        clean_sales["gross_revenue"] > 0,
        (clean_sales["gross_profit"] / clean_sales["gross_revenue"] * 100.0).round(2),
        np.nan,
    )

    clean_sales = clean_sales.sort_values(["order_date", "order_id"]).reset_index(drop=True)
    report.clean_sales_rows = len(clean_sales)

    quarantine_df = (
        pd.concat(quarantine_frames, ignore_index=True)
        if quarantine_frames
        else pd.DataFrame(columns=list(clean_sales.columns) + ["quarantine_reason"])
    )

    return CleaningResult(
        clean_sales=clean_sales,
        returns=returns_df,
        quarantine=quarantine_df,
        catalog=catalog_df,
        report=report,
    )


def export_clean_excel(result: CleaningResult, output_path: Path | str | None = None) -> bytes:
    """Export cleaned data, audit report, returns, and quarantine to a polished Excel workbook."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        result.report.to_dataframe().to_excel(writer, sheet_name="Data_Quality_Audit", index=False)
        result.clean_sales.to_excel(writer, sheet_name="Clean_Sales", index=False)
        result.returns.to_excel(writer, sheet_name="Returns_Log", index=False)
        result.quarantine.to_excel(writer, sheet_name="Quarantined_Rows", index=False)

        # Auto-fit column widths neatly for client-ready presentation
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            for col_cells in ws.columns:
                col_letter = openpyxl.utils.get_column_letter(col_cells[0].column)
                max_len = max(len(str(c.value or "")) for c in col_cells[:200])
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 42)

    data = buf.getvalue()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    return data


def run_default_cleaning(project_root: Path | str | None = None) -> CleaningResult:
    """Run cleaning pipeline on data/raw/* and save outputs to data/processed/."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    sales_files = sorted(p for p in raw_dir.glob("sales_*.xlsx"))
    catalog_path = raw_dir / "product_catalog.xlsx"

    result = clean_sales_files(sales_files, catalog_source=catalog_path)

    result.clean_sales.to_csv(proc_dir / "clean_sales.csv", index=False)
    result.returns.to_csv(proc_dir / "returns.csv", index=False)
    result.quarantine.to_csv(proc_dir / "quarantine.csv", index=False)
    result.report.to_dataframe().to_csv(proc_dir / "data_quality_audit.csv", index=False)
    export_clean_excel(result, proc_dir / "cleaned_sales_report.xlsx")
    return result


if __name__ == "__main__":
    res = run_default_cleaning()
    print("=== DATA QUALITY AUDIT REPORT ===")
    print(res.report.to_dataframe().to_string(index=False))
