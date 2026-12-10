"""
BizMetrics – Business KPI and Statistics Calculator
Flask backend for CSV sales ingestion, KPI calculation, descriptive statistics,
Chart.js dashboard data preparation, and rule-based AI business insights.
"""

import os
import re
import uuid
import shutil
from datetime import datetime

import numpy as np
import pandas as pd
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "sample_sales.csv")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("BIZMETRICS_SECRET_KEY", "bizmetrics-dev-secret-key-2026")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max CSV upload

ALLOWED_EXTENSIONS = {"csv"}

# Column recognition aliases (normalized to lowercase alphanumeric + underscores)
COLUMN_ALIASES = {
    "order_id": [
        "order_id", "orderid", "order_no", "order_number", "invoice_id",
        "invoice_no", "invoice_number", "transaction_id", "tx_id",
        "receipt_id", "order", "id",
    ],
    "product_name": [
        "product_name", "product", "item_name", "item", "product_title",
        "sku_name", "merchandise", "goods", "description", "service",
    ],
    "category": [
        "category", "product_category", "item_category", "department",
        "product_type", "group", "segment", "type", "line",
    ],
    "quantity": [
        "quantity", "qty", "units", "unit_sold", "units_sold",
        "count", "qnty", "order_qty", "item_qty",
    ],
    "unit_price": [
        "unit_price", "price", "price_per_unit", "rate", "selling_price",
        "item_price", "cost_per_unit", "unit_cost",
    ],
    "total_sales": [
        "total_sales", "total_sale", "sales", "revenue", "total_revenue",
        "total_amount", "amount", "total", "net_sales", "gross_sales",
        "line_total", "subtotal", "order_total", "sale_amount", "sales_amount",
    ],
    "order_date": [
        "order_date", "date", "sale_date", "sales_date", "transaction_date",
        "invoice_date", "created_at", "order_dt", "dt", "timestamp",
    ],
}

CANONICAL_LABELS = {
    "order_id": "Order ID",
    "product_name": "Product Name",
    "category": "Category",
    "quantity": "Quantity",
    "unit_price": "Unit Price",
    "total_sales": "Total Sales",
    "order_date": "Order Date",
}


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------

def format_currency(value):
    """Format a numeric value as USD currency string."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def format_number(value, decimals=0):
    """Format an integer or float with thousands separators."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    if decimals == 0:
        return f"{int(round(value)):,}"
    return f"{value:,.{decimals}f}"


app.jinja_env.filters["currency"] = format_currency
app.jinja_env.filters["number"] = format_number


# ---------------------------------------------------------------------------
# 1. Column Normalization & CSV Loading
# ---------------------------------------------------------------------------

def _normalize_col_name(col_name):
    """Normalize a raw CSV column header for flexible matching."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(col_name).strip().lower())
    return cleaned.strip("_")


def detect_columns(df):
    """
    Map raw DataFrame column names to canonical BizMetrics column keys.
    Returns a dict: {canonical_key: original_column_name}.
    """
    normalized_to_original = {}
    for col in df.columns:
        norm = _normalize_col_name(col)
        if norm not in normalized_to_original:
            normalized_to_original[norm] = col

    mapping = {}
    used_originals = set()

    for canonical_key, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized_to_original:
                orig = normalized_to_original[alias]
                if orig not in used_originals:
                    mapping[canonical_key] = orig
                    used_originals.add(orig)
                    break

    return mapping


def _clean_numeric_series(series):
    """
    Strip common currency symbols, commas, and whitespace before converting
    a Pandas Series to numeric floats. Invalid entries become NaN.
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(r"[$€£₹,\s]", "", regex=True)
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "null": np.nan, "N/A": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _read_csv_with_fallback(file_path):
    """Attempt to read a CSV file with common encodings."""
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]
    last_error = None
    for enc in encodings:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError:
            raise ValueError("The uploaded CSV file is empty and contains no columns or rows.")
        except pd.errors.ParserError as exc:
            raise ValueError(f"Could not parse the CSV file. Please check delimiter and quote formatting ({exc}).")
    raise ValueError(f"Unable to decode the CSV file text encoding ({last_error}).")


def load_and_process_csv(file_path):
    """
    Read, validate, clean, and enrich a sales CSV file.
    Returns (processed_dict, error_message).
    """
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        return None, "The uploaded file is empty (0 bytes). Please upload a valid CSV file with sales records."

    try:
        raw_df = _read_csv_with_fallback(file_path)
    except ValueError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Failed to read the CSV file: {exc}"

    if raw_df.empty or len(raw_df.columns) == 0:
        return None, "The uploaded CSV file contains headers only or has no data rows."

    # Drop completely empty rows
    raw_df = raw_df.dropna(how="all").copy()
    if raw_df.empty:
        return None, "All rows in the uploaded CSV file are blank."

    col_map = detect_columns(raw_df)

    has_total_sales = "total_sales" in col_map
    has_qty_and_price = "quantity" in col_map and "unit_price" in col_map

    if not has_total_sales and not has_qty_and_price:
        detected_list = ", ".join(str(c) for c in raw_df.columns)
        return (
            None,
            "Missing sales amount information. Your CSV must include a 'Total Sales' / 'Revenue' column, "
            "or both 'Quantity' and 'Unit Price' columns so Total Sales can be calculated automatically. "
            f"Columns found: [{detected_list}].",
        )

    work_df = pd.DataFrame(index=raw_df.index)

    # Clean mapped columns into canonical DataFrame
    if "order_id" in col_map:
        work_df["order_id"] = (
            raw_df[col_map["order_id"]]
            .astype(str)
            .str.strip()
            .replace({"nan": np.nan, "None": np.nan, "": np.nan})
        )

    if "product_name" in col_map:
        work_df["product_name"] = (
            raw_df[col_map["product_name"]]
            .astype(str)
            .str.strip()
            .replace({"nan": np.nan, "None": np.nan, "": np.nan})
        )

    if "category" in col_map:
        work_df["category"] = (
            raw_df[col_map["category"]]
            .astype(str)
            .str.strip()
            .replace({"nan": np.nan, "None": np.nan, "": np.nan})
        )

    if "quantity" in col_map:
        work_df["quantity"] = _clean_numeric_series(raw_df[col_map["quantity"]])

    if "unit_price" in col_map:
        work_df["unit_price"] = _clean_numeric_series(raw_df[col_map["unit_price"]])

    auto_calculated_sales = False
    filled_missing_sales_count = 0

    if has_total_sales:
        work_df["total_sales"] = _clean_numeric_series(raw_df[col_map["total_sales"]])
        if has_qty_and_price:
            missing_mask = work_df["total_sales"].isna() & work_df["quantity"].notna() & work_df["unit_price"].notna()
            filled_missing_sales_count = int(missing_mask.sum())
            if filled_missing_sales_count > 0:
                work_df.loc[missing_mask, "total_sales"] = (
                    work_df.loc[missing_mask, "quantity"] * work_df.loc[missing_mask, "unit_price"]
                )
    else:
        work_df["total_sales"] = work_df["quantity"] * work_df["unit_price"]
        auto_calculated_sales = True

    total_raw_rows = len(work_df)
    invalid_sales_mask = work_df["total_sales"].isna() | ~np.isfinite(work_df["total_sales"])
    invalid_sales_count = int(invalid_sales_mask.sum())

    valid_df = work_df.loc[~invalid_sales_mask].copy()
    if valid_df.empty:
        return (
            None,
            "No valid numeric sales values were found in the dataset. Please verify that your sales, "
            "quantity, or price columns contain valid numbers.",
        )

    # Parse dates if Order Date exists
    valid_dates_count = 0
    invalid_dates_count = 0
    if "order_date" in col_map:
        parsed_dates = pd.to_datetime(raw_df.loc[valid_df.index, col_map["order_date"]], errors="coerce")
        valid_df["order_date"] = parsed_dates
        valid_dates_count = int(parsed_dates.notna().sum())
        invalid_dates_count = int(parsed_dates.isna().sum())

    # Prepare preview table from the original raw_df (add computed Total_Sales if auto-calculated)
    preview_df = raw_df.copy()
    if auto_calculated_sales and "Total_Sales (Computed)" not in preview_df.columns:
        preview_df["Total_Sales (Computed)"] = work_df["total_sales"].round(2)

    max_preview_rows = 200
    preview_truncated = len(preview_df) > max_preview_rows
    preview_slice = preview_df.head(max_preview_rows)
    preview_rows = [
        ["—" if pd.isna(val) else str(val) for val in row]
        for row in preview_slice.itertuples(index=False, name=None)
    ]

    return {
        "raw_row_count": int(total_raw_rows),
        "raw_col_count": int(len(raw_df.columns)),
        "valid_row_count": int(len(valid_df)),
        "invalid_sales_count": invalid_sales_count,
        "valid_dates_count": valid_dates_count,
        "invalid_dates_count": invalid_dates_count,
        "auto_calculated_sales": auto_calculated_sales,
        "filled_missing_sales_count": filled_missing_sales_count,
        "col_map": col_map,
        "recognized_columns": [
            {"key": k, "label": CANONICAL_LABELS[k], "source": v}
            for k, v in col_map.items()
        ],
        "preview_columns": [str(c) for c in preview_slice.columns],
        "preview_rows": preview_rows,
        "preview_truncated": preview_truncated,
        "preview_shown_count": int(len(preview_slice)),
        "valid_df": valid_df,
    }, None


# ---------------------------------------------------------------------------
# 2. Business KPI Calculator
# ---------------------------------------------------------------------------

def calculate_kpis(processed):
    """Calculate the 7 core business KPIs from the validated sales DataFrame."""
    df = processed["valid_df"]
    sales = df["total_sales"]

    total_revenue = float(sales.sum())

    if "order_id" in df.columns and df["order_id"].notna().any():
        total_orders = int(df["order_id"].dropna().nunique())
        orders_basis = "unique Order IDs"
    else:
        total_orders = int(len(df))
        orders_basis = "sales records"

    average_sales = total_revenue / total_orders if total_orders > 0 else 0.0
    min_sales = float(sales.min())
    max_sales = float(sales.max())

    if "quantity" in df.columns and df["quantity"].notna().any():
        total_quantity = float(df["quantity"].dropna().sum())
        has_quantity = True
    else:
        total_quantity = None
        has_quantity = False

    top_product_name = "N/A"
    top_product_revenue = None
    top_product_share = None
    if "product_name" in df.columns and df["product_name"].notna().any():
        product_rev = (
            df.dropna(subset=["product_name"])
            .groupby("product_name", as_index=True)["total_sales"]
            .sum()
            .sort_values(ascending=False)
        )
        if not product_rev.empty:
            top_product_name = str(product_rev.index[0])
            top_product_revenue = float(product_rev.iloc[0])
            top_product_share = (top_product_revenue / total_revenue * 100.0) if total_revenue > 0 else 0.0

    kpi_cards = [
        {
            "key": "total_revenue",
            "name": "Total Revenue",
            "value": format_currency(total_revenue),
            "raw": total_revenue,
            "explanation": "Sum of all valid sales amounts across the uploaded dataset.",
            "accent": "primary",
        },
        {
            "key": "average_sales",
            "name": "Average Sales",
            "value": format_currency(average_sales),
            "raw": average_sales,
            "explanation": f"Average revenue per order (calculated across {total_orders:,} {orders_basis}).",
            "accent": "info",
        },
        {
            "key": "total_orders",
            "name": "Total Orders",
            "value": format_number(total_orders),
            "raw": total_orders,
            "explanation": f"Total count of {orders_basis} recorded in your sales data.",
            "accent": "info",
        },
        {
            "key": "min_sales",
            "name": "Minimum Sales",
            "value": format_currency(min_sales),
            "raw": min_sales,
            "explanation": "Lowest single transaction or line-item sales value recorded.",
            "accent": "slate",
        },
        {
            "key": "max_sales",
            "name": "Maximum Sales",
            "value": format_currency(max_sales),
            "raw": max_sales,
            "explanation": "Highest single transaction or line-item sales value recorded.",
            "accent": "success",
        },
        {
            "key": "total_quantity",
            "name": "Total Quantity Sold",
            "value": format_number(total_quantity) if has_quantity else "N/A",
            "raw": total_quantity,
            "explanation": (
                "Total number of product units sold across all valid records."
                if has_quantity
                else "Quantity column was not found in the uploaded dataset."
            ),
            "accent": "info",
        },
        {
            "key": "top_product",
            "name": "Highest Revenue Product",
            "value": top_product_name,
            "subvalue": (
                f"{format_currency(top_product_revenue)} ({top_product_share:.1f}% of revenue)"
                if top_product_revenue is not None
                else "Product Name column unavailable"
            ),
            "raw": top_product_revenue,
            "share": top_product_share,
            "explanation": "Product generating the highest cumulative sales revenue.",
            "accent": "highlight",
        },
    ]

    return {
        "cards": kpi_cards,
        "total_revenue": total_revenue,
        "average_sales": average_sales,
        "total_orders": total_orders,
        "orders_basis": orders_basis,
        "min_sales": min_sales,
        "max_sales": max_sales,
        "total_quantity": total_quantity,
        "has_quantity": has_quantity,
        "top_product_name": top_product_name,
        "top_product_revenue": top_product_revenue,
        "top_product_share": top_product_share,
    }


# ---------------------------------------------------------------------------
# 3. Descriptive Statistics Calculator
# ---------------------------------------------------------------------------

def calculate_descriptive_statistics(processed):
    """
    Calculate the 10 descriptive statistics on the valid sales/revenue column
    using Pandas and NumPy, paired with plain-English explanations.
    """
    df = processed["valid_df"]
    sales_series = df["total_sales"].dropna().astype(float)
    arr = sales_series.to_numpy(dtype=float)

    count_val = int(len(arr))
    total_val = float(np.sum(arr))
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    range_val = float(max_val - min_val)
    std_val = float(np.std(arr, ddof=1)) if count_val > 1 else 0.0
    var_val = float(np.var(arr, ddof=1)) if count_val > 1 else 0.0

    # Robust Mode handling using value_counts
    freq_counts = sales_series.round(2).value_counts()
    max_freq = int(freq_counts.iloc[0]) if not freq_counts.empty else 0
    if max_freq <= 1:
        mode_display = "No repeated value"
        mode_subnote = "Every sales amount in the dataset occurs only once."
        mode_numeric = None
    else:
        top_modes = freq_counts[freq_counts == max_freq].index.tolist()
        mode_numeric = float(top_modes[0])
        shown_modes = ", ".join(format_currency(float(m)) for m in top_modes[:3])
        extra = f" (+{len(top_modes) - 3} more)" if len(top_modes) > 3 else ""
        mode_display = f"{shown_modes}{extra}"
        mode_subnote = f"Appears {max_freq} times in the dataset."

    cv_val = (std_val / mean_val) if mean_val > 0 else 0.0

    items = [
        {
            "name": "Mean",
            "value": format_currency(mean_val),
            "raw": mean_val,
            "explanation": (
                "The arithmetic average of all sales entries (Total Revenue divided by Count). "
                "Useful as a baseline, though a few very large orders can pull it upward."
            ),
        },
        {
            "name": "Median",
            "value": format_currency(median_val),
            "raw": median_val,
            "explanation": (
                "The middle sales value when all records are sorted from lowest to highest. "
                "Half of your sales are above this number and half are below, making it resistant to extreme outliers."
            ),
        },
        {
            "name": "Mode",
            "value": mode_display,
            "raw": mode_numeric,
            "subnote": mode_subnote,
            "explanation": (
                "The most frequently occurring sales amount. Helps you spot your most common order size or popular price tier."
            ),
        },
        {
            "name": "Minimum",
            "value": format_currency(min_val),
            "raw": min_val,
            "explanation": "The smallest sales amount recorded in your dataset.",
        },
        {
            "name": "Maximum",
            "value": format_currency(max_val),
            "raw": max_val,
            "explanation": "The largest single sales amount recorded in your dataset.",
        },
        {
            "name": "Range",
            "value": format_currency(range_val),
            "raw": range_val,
            "explanation": (
                "The difference between Maximum and Minimum sales. A wider range indicates a broad gap "
                "between your smallest and largest transactions."
            ),
        },
        {
            "name": "Standard Deviation",
            "value": format_currency(std_val),
            "raw": std_val,
            "explanation": (
                "Measures how spread out your sales values are around the Mean. "
                "A smaller number means consistent order sizes; a larger number means order values fluctuate widely."
            ),
        },
        {
            "name": "Variance",
            "value": format_number(var_val, decimals=2),
            "raw": var_val,
            "explanation": (
                "The squared average distance from the Mean (in squared currency units). "
                "Used alongside Standard Deviation to quantify overall sales volatility."
            ),
        },
        {
            "name": "Total",
            "value": format_currency(total_val),
            "raw": total_val,
            "explanation": "The grand sum of all valid sales amounts in the revenue column.",
        },
        {
            "name": "Count",
            "value": format_number(count_val),
            "raw": count_val,
            "explanation": "The total number of valid numeric sales records included in these calculations.",
        },
    ]

    return {
        "metrics": items,
        "mean": mean_val,
        "median": median_val,
        "mode_display": mode_display,
        "mode_numeric": mode_numeric,
        "min": min_val,
        "max": max_val,
        "range": range_val,
        "std_dev": std_val,
        "variance": var_val,
        "total": total_val,
        "count": count_val,
        "cv": cv_val,
    }


# ---------------------------------------------------------------------------
# 4. Chart.js Data Preparation
# ---------------------------------------------------------------------------

def prepare_chart_data(processed):
    """Build JSON-serializable payloads for the 4 Chart.js dashboard charts."""
    df = processed["valid_df"]

    # 1. Bar Chart: Revenue by Product
    product_chart = {"available": False, "labels": [], "values": [], "message": ""}
    if "product_name" in df.columns and df["product_name"].notna().any():
        prod_series = (
            df.dropna(subset=["product_name"])
            .groupby("product_name")["total_sales"]
            .sum()
            .sort_values(ascending=False)
        )
        truncated = len(prod_series) > 12
        prod_top = prod_series.head(12)
        product_chart = {
            "available": True,
            "labels": [str(x) for x in prod_top.index],
            "values": [round(float(v), 2) for v in prod_top.values],
            "subtitle": "Top 12 products by revenue" if truncated else "All products ranked by revenue",
        }
    else:
        product_chart["message"] = "Product Name column is unavailable in this dataset, so Revenue by Product cannot be displayed."

    # 2. Pie Chart: Revenue Distribution by Category
    category_rev_chart = {"available": False, "labels": [], "values": [], "message": ""}
    if "category" in df.columns and df["category"].notna().any():
        cat_rev = (
            df.dropna(subset=["category"])
            .groupby("category")["total_sales"]
            .sum()
            .sort_values(ascending=False)
        )
        category_rev_chart = {
            "available": True,
            "labels": [str(x) for x in cat_rev.index],
            "values": [round(float(v), 2) for v in cat_rev.values],
        }
    else:
        category_rev_chart["message"] = "Category column is unavailable in this dataset, so Revenue by Category cannot be displayed."

    # 3. Line Chart: Sales Trends Over Time
    trend_chart = {"available": False, "labels": [], "values": [], "message": "", "granularity": "daily"}
    if "order_date" in df.columns and df["order_date"].notna().any():
        dated_df = df.dropna(subset=["order_date"]).copy()
        unique_days = dated_df["order_date"].dt.date.nunique()
        if unique_days > 45:
            dated_df["period"] = dated_df["order_date"].dt.to_period("M").astype(str)
            granularity = "monthly"
        else:
            dated_df["period"] = dated_df["order_date"].dt.strftime("%Y-%m-%d")
            granularity = "daily"

        trend_series = dated_df.groupby("period")["total_sales"].sum().sort_index()
        trend_chart = {
            "available": True,
            "labels": [str(x) for x in trend_series.index],
            "values": [round(float(v), 2) for v in trend_series.values],
            "granularity": granularity,
            "subtitle": "Monthly revenue totals" if granularity == "monthly" else "Daily revenue totals",
        }
    else:
        trend_chart["message"] = "Valid Order Date data is unavailable in this dataset, so Sales Trends Over Time cannot be displayed."

    # 4. Doughnut Chart: Order Distribution by Category
    category_orders_chart = {"available": False, "labels": [], "values": [], "message": ""}
    if "category" in df.columns and df["category"].notna().any():
        cat_df = df.dropna(subset=["category"])
        if "order_id" in cat_df.columns and cat_df["order_id"].notna().any():
            cat_orders = cat_df.groupby("category")["order_id"].nunique().sort_values(ascending=False)
        else:
            cat_orders = cat_df.groupby("category")["total_sales"].count().sort_values(ascending=False)

        category_orders_chart = {
            "available": True,
            "labels": [str(x) for x in cat_orders.index],
            "values": [int(v) for v in cat_orders.values],
        }
    else:
        category_orders_chart["message"] = "Category column is unavailable in this dataset, so Order Distribution by Category cannot be displayed."

    return {
        "product_revenue": product_chart,
        "category_revenue": category_rev_chart,
        "sales_trend": trend_chart,
        "category_orders": category_orders_chart,
    }


# ---------------------------------------------------------------------------
# 5. Rule-Based AI Business Insights Engine
# ---------------------------------------------------------------------------

def generate_ai_insights(processed, kpis, stats):
    """
    Generate grounded, rule-based business insights and practical recommendations
    derived strictly from calculated KPIs, descriptive statistics, and dataset slices.
    """
    df = processed["valid_df"]
    total_rev = kpis["total_revenue"]
    total_orders = kpis["total_orders"]
    avg_sales = kpis["average_sales"]
    mean_val = stats["mean"]
    median_val = stats["median"]
    min_val = stats["min"]
    max_val = stats["max"]
    range_val = stats["range"]
    std_val = stats["std_dev"]
    cv_val = stats["cv"]

    # 1. Overall Business Performance Summary
    summary_parts = [
        f"Your dataset captures {total_orders:,} {kpis['orders_basis']} ({stats['count']:,} valid sales records) "
        f"generating {format_currency(total_rev)} in total revenue, with an average sales value of "
        f"{format_currency(avg_sales)} per order."
    ]
    if kpis["has_quantity"] and kpis["total_quantity"] is not None:
        summary_parts.append(
            f"A total of {format_number(kpis['total_quantity'])} units were sold across these transactions."
        )
    if "order_date" in df.columns and df["order_date"].notna().any():
        min_dt = df["order_date"].min().strftime("%b %d, %Y")
        max_dt = df["order_date"].max().strftime("%b %d, %Y")
        summary_parts.append(f"The recorded sales span from {min_dt} to {max_dt}.")

    overall_summary = " ".join(summary_parts)

    # 2. KPI Explanations & Distribution Diagnosis
    kpi_explanations = []

    # Average sales vs Median / Distribution
    if median_val > 0 and mean_val > median_val * 1.2:
        kpi_explanations.append({
            "title": "Average Sales vs. Typical Order (Right-Skewed)",
            "badge": "Distribution",
            "status": "info",
            "text": (
                f"Your average sales value ({format_currency(avg_sales)}) is noticeably higher than your median "
                f"sales value ({format_currency(median_val)}). This means a smaller number of high-value orders "
                f"(up to {format_currency(max_val)}) are pulling the average upward, while half of your transactions "
                f"are at or below {format_currency(median_val)}."
            ),
        })
    elif max_val > 0 and avg_sales < (max_val * 0.35) and stats["count"] >= 3:
        kpi_explanations.append({
            "title": "Relatively Low Average Order Value",
            "badge": "Pricing & Basket",
            "status": "warning",
            "text": (
                f"Your average sales value ({format_currency(avg_sales)}) is relatively low compared with your "
                f"highest transaction ({format_currency(max_val)}) and overall sales range ({format_currency(range_val)}). "
                "Most orders sit near the lower end of your revenue distribution."
            ),
        })
    else:
        kpi_explanations.append({
            "title": "Balanced Average Sales Performance",
            "badge": "Order Value",
            "status": "positive",
            "text": (
                f"Your average sales value ({format_currency(avg_sales)}) aligns closely with your median "
                f"({format_currency(median_val)}), indicating a balanced mix of order sizes without extreme distortion."
            ),
        })

    # Variability / Consistency Check
    if stats["count"] > 1:
        if cv_val >= 0.70:
            kpi_explanations.append({
                "title": "High Sales Variability (Inconsistent Order Sizes)",
                "badge": "Consistency",
                "status": "warning",
                "text": (
                    f"Sales vary significantly across transactions, with a standard deviation of {format_currency(std_val)} "
                    f"and a spread of {format_currency(range_val)} between your lowest ({format_currency(min_val)}) and "
                    f"highest ({format_currency(max_val)}) sale. Revenue predictability from order to order is low."
                ),
            })
        elif cv_val >= 0.35:
            kpi_explanations.append({
                "title": "Moderate Sales Variability",
                "badge": "Consistency",
                "status": "info",
                "text": (
                    f"Your sales show moderate variation (standard deviation of {format_currency(std_val)} around a mean "
                    f"of {format_currency(mean_val)}), reflecting a healthy mix of small everyday orders and larger purchases."
                ),
            })
        else:
            kpi_explanations.append({
                "title": "Consistent, Predictable Sales Values",
                "badge": "Consistency",
                "status": "positive",
                "text": (
                    f"Order amounts are steady and predictable, with a low standard deviation of {format_currency(std_val)} "
                    f"compared to your mean of {format_currency(mean_val)}."
                ),
            })

    # 3. Top-Performing Product & Category Concentration
    top_product_insight = None
    top_cat_name = None
    top_cat_share = None

    if "product_name" in df.columns and df["product_name"].notna().any():
        prod_rev = (
            df.dropna(subset=["product_name"])
            .groupby("product_name")["total_sales"]
            .sum()
            .sort_values(ascending=False)
        )
        if not prod_rev.empty:
            lead_prod = str(prod_rev.index[0])
            lead_rev = float(prod_rev.iloc[0])
            lead_share = (lead_rev / total_rev * 100.0) if total_rev > 0 else 0.0
            runner_up_text = ""
            if len(prod_rev) > 1:
                second_prod = str(prod_rev.index[1])
                second_rev = float(prod_rev.iloc[1])
                runner_up_text = f" Followed by {second_prod} at {format_currency(second_rev)}."

            top_product_insight = {
                "product": lead_prod,
                "revenue": format_currency(lead_rev),
                "share": round(lead_share, 1),
                "summary": (
                    f"{lead_prod} is your leading revenue-generating product, producing {format_currency(lead_rev)} "
                    f"({lead_share:.1f}% of total revenue).{runner_up_text}"
                ),
            }

    if "category" in df.columns and df["category"].notna().any():
        cat_rev = (
            df.dropna(subset=["category"])
            .groupby("category")["total_sales"]
            .sum()
            .sort_values(ascending=False)
        )
        if not cat_rev.empty:
            top_cat_name = str(cat_rev.index[0])
            top_cat_rev = float(cat_rev.iloc[0])
            top_cat_share = (top_cat_rev / total_rev * 100.0) if total_rev > 0 else 0.0
            if top_cat_share >= 45.0:
                kpi_explanations.append({
                    "title": f"Strong Category Dominance: {top_cat_name}",
                    "badge": "Category Share",
                    "status": "info",
                    "text": (
                        f"The '{top_cat_name}' category alone contributes {format_currency(top_cat_rev)} "
                        f"({top_cat_share:.1f}% of total revenue), making it the primary financial pillar of your business."
                    ),
                })
            else:
                kpi_explanations.append({
                    "title": f"Top Category: {top_cat_name}",
                    "badge": "Category Share",
                    "status": "positive",
                    "text": (
                        f"'{top_cat_name}' leads all categories with {format_currency(top_cat_rev)} ({top_cat_share:.1f}% share), "
                        "while other categories also contribute meaningfully to overall revenue."
                    ),
                })

    # 4. Sales Trend Analysis (when valid date data exists)
    trend_analysis = {
        "available": False,
        "direction": "unavailable",
        "headline": "Sales Trend Unavailable",
        "detail": (
            "No valid Order Date values were found in the uploaded dataset. "
            "Include an Order_Date column (for example, YYYY-MM-DD) to unlock time-based trend insights."
        ),
    }

    if "order_date" in df.columns and df["order_date"].notna().any():
        dated_df = df.dropna(subset=["order_date"]).copy()
        dated_df["day"] = dated_df["order_date"].dt.date
        daily_rev = dated_df.groupby("day")["total_sales"].sum().sort_index()

        if len(daily_rev) >= 2:
            y_vals = daily_rev.to_numpy(dtype=float)
            x_vals = np.arange(len(y_vals), dtype=float)
            slope = float(np.polyfit(x_vals, y_vals, 1)[0])

            mid = len(y_vals) // 2
            first_half_avg = float(np.mean(y_vals[:mid]))
            second_half_avg = float(np.mean(y_vals[mid:]))
            pct_change = ((second_half_avg - first_half_avg) / first_half_avg * 100.0) if first_half_avg > 0 else 0.0

            peak_date = daily_rev.idxmax().strftime("%b %d, %Y")
            peak_val = float(daily_rev.max())
            low_date = daily_rev.idxmin().strftime("%b %d, %Y")
            low_val = float(daily_rev.min())

            if pct_change >= 10.0 and slope > 0:
                direction = "increasing"
                headline = "Positive Upward Sales Trend"
                detail = (
                    f"Revenue is trending upward over time: average daily sales rose by {pct_change:.1f}% from "
                    f"{format_currency(first_half_avg)} in the earlier half of the period to "
                    f"{format_currency(second_half_avg)} in the second half. Peak sales occurred on {peak_date} "
                    f"({format_currency(peak_val)})."
                )
            elif pct_change <= -10.0 and slope < 0:
                direction = "decreasing"
                headline = "Declining Sales Trend Detected"
                detail = (
                    f"Revenue shows a downward trend: average daily sales declined by {abs(pct_change):.1f}% from "
                    f"{format_currency(first_half_avg)} in the earlier half to {format_currency(second_half_avg)} "
                    f"in the second half. Lowest daily revenue was recorded on {low_date} ({format_currency(low_val)})."
                )
            else:
                direction = "stable"
                headline = "Stable Sales Trend Over Time"
                detail = (
                    f"Sales remained relatively steady across the period ({pct_change:+.1f}% change between the first "
                    f"and second half). Peak revenue occurred on {peak_date} ({format_currency(peak_val)})."
                )

            trend_analysis = {
                "available": True,
                "direction": direction,
                "headline": headline,
                "detail": detail,
                "peak_date": peak_date,
                "peak_value": format_currency(peak_val),
                "low_date": low_date,
                "low_value": format_currency(low_val),
            }
        else:
            single_date = daily_rev.index[0].strftime("%b %d, %Y")
            trend_analysis = {
                "available": False,
                "direction": "insufficient",
                "headline": "Single-Date Snapshot Only",
                "detail": (
                    f"All dated records fall on a single date ({single_date}). "
                    "At least two distinct dates are required to detect an upward or downward trend."
                ),
            }

    # 5. Three Practical Business Suggestions (strictly grounded in calculated metrics)
    suggestions = []

    if top_product_insight and kpis["top_product_share"] is not None:
        if kpis["top_product_share"] >= 30.0:
            suggestions.append({
                "title": f"Protect Stock & Cross-Sell Around {kpis['top_product_name']}",
                "description": (
                    f"Since {kpis['top_product_name']} drives {kpis['top_product_share']:.1f}% of your revenue "
                    f"({format_currency(kpis['top_product_revenue'])}), prevent stockouts on this flagship item and "
                    "bundle slower-moving items with it to boost secondary product sales."
                ),
            })
        else:
            suggestions.append({
                "title": f"Feature {kpis['top_product_name']} in Promotions",
                "description": (
                    f"{kpis['top_product_name']} leads your catalog at {format_currency(kpis['top_product_revenue'])} "
                    f"({kpis['top_product_share']:.1f}% share). Highlighting it in marketing campaigns can attract more "
                    "customers and lift repeat orders."
                ),
            })

    if top_cat_name and top_cat_share is not None and top_cat_share >= 45.0:
        suggestions.append({
            "title": f"Reduce Dependency on '{top_cat_name}'",
            "description": (
                f"'{top_cat_name}' accounts for {top_cat_share:.1f}% of total revenue. Expanding promotions or "
                "new offerings in your smaller categories will create a more resilient revenue mix."
            ),
        })

    if mean_val > median_val * 1.15 or (max_val > 0 and avg_sales < max_val * 0.4):
        suggestions.append({
            "title": "Increase Average Order Value with Bundles or Tiered Discounts",
            "description": (
                f"Half of your orders are at or below {format_currency(median_val)}, whereas top orders reach "
                f"{format_currency(max_val)}. Introduce minimum-spend perks (such as free shipping or multi-unit bundles) "
                f"slightly above {format_currency(median_val)} to nudge typical orders upward."
            ),
        })

    if trend_analysis["available"]:
        if trend_analysis["direction"] == "decreasing":
            suggestions.append({
                "title": "Run Re-Engagement Campaigns to Reverse the Revenue Dip",
                "description": (
                    f"With sales trending down toward the end of the period (low of {trend_analysis['low_value']} on "
                    f"{trend_analysis['low_date']}), launch targeted follow-up offers for past buyers and test seasonal discounts."
                ),
            })
        elif trend_analysis["direction"] == "increasing":
            suggestions.append({
                "title": "Scale Inventory & Ad Spend Behind Your Upward Momentum",
                "description": (
                    f"Your revenue is growing (peaking at {trend_analysis['peak_value']} on {trend_analysis['peak_date']}). "
                    "Review what drove demand during your recent high-performing days and allocate extra inventory before demand spikes."
                ),
            })

    if cv_val >= 0.70 and len(suggestions) < 3:
        suggestions.append({
            "title": "Smooth Out Revenue Fluctuations with Recurring Packages",
            "description": (
                f"Because transaction sizes vary widely (standard deviation of {format_currency(std_val)}), "
                "consider offering subscription refills, maintenance plans, or retainer packages to build steadier baseline cash flow."
            ),
        })

    # Ensure we always deliver 3 concrete, data-supported suggestions
    fallback_suggestions = [
        {
            "title": "Track Order Dates & Unit Quantities Consistently",
            "description": (
                f"You currently have {stats['count']:,} valid sales records totaling {format_currency(total_rev)}. "
                "Keeping Order_Date, Quantity, and Category fields complete on every invoice enables sharper seasonal forecasting."
            ),
        },
        {
            "title": "Audit Low-Ticket Orders for Upsell Opportunities",
            "description": (
                f"Your minimum recorded sale is {format_currency(min_val)} compared to an average of "
                f"{format_currency(avg_sales)}. Adding low-cost add-on items at checkout can raise smaller baskets effortlessly."
            ),
        },
        {
            "title": "Benchmark Weekly Revenue Against Your Current Mean",
            "description": (
                f"Use your current mean order value ({format_currency(mean_val)}) and median ({format_currency(median_val)}) "
                "as monthly KPI targets so you can spot pricing or demand shifts early."
            ),
        },
    ]

    for fb in fallback_suggestions:
        if len(suggestions) >= 3:
            break
        suggestions.append(fb)

    return {
        "overall_summary": overall_summary,
        "kpi_explanations": kpi_explanations,
        "top_product": top_product_insight,
        "trend_analysis": trend_analysis,
        "suggestions": suggestions[:3],
    }


# ---------------------------------------------------------------------------
# Session Dataset Helpers
# ---------------------------------------------------------------------------

def _allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _get_session_file_path():
    """Return the stored CSV file path for the current browser session, if present."""
    dataset_id = session.get("dataset_id")
    if not dataset_id:
        return None
    # Sanitize dataset_id to prevent path traversal
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(dataset_id))
    candidate = os.path.join(UPLOAD_FOLDER, f"{safe_id}.csv")
    if os.path.exists(candidate):
        return candidate
    return None


def get_active_analysis():
    """
    Load the current session's CSV and compute KPIs, statistics, charts, and insights.
    Returns None if no dataset is currently loaded in this session.
    """
    file_path = _get_session_file_path()
    if not file_path:
        return None

    processed, error = load_and_process_csv(file_path)
    if error or processed is None:
        return None

    kpis = calculate_kpis(processed)
    stats = calculate_descriptive_statistics(processed)
    charts = prepare_chart_data(processed)
    insights = generate_ai_insights(processed, kpis, stats)

    return {
        "filename": session.get("dataset_filename", "uploaded_sales.csv"),
        "uploaded_at": session.get("uploaded_at", ""),
        "processed": processed,
        "kpis": kpis,
        "stats": stats,
        "charts": charts,
        "insights": insights,
    }


@app.context_processor
def inject_active_dataset_meta():
    """Expose active dataset name across all templates for navbar status badge."""
    file_path = _get_session_file_path()
    return {
        "active_dataset_name": session.get("dataset_filename") if file_path else None,
        "has_active_dataset": file_path is not None,
    }


# ---------------------------------------------------------------------------
# 6. Flask Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Home page introducing BizMetrics and its five core features."""
    return render_template("index.html", active_page="home")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    """Upload and validate CSV sales data, or load the built-in sample dataset."""
    if request.method == "POST":
        action = request.form.get("action", "upload")

        # One-click load of the bundled sample dataset
        if action == "load_sample":
            if not os.path.exists(SAMPLE_CSV_PATH):
                flash("Sample dataset file (sample_sales.csv) was not found.", "error")
                return redirect(url_for("upload"))

            dataset_id = session.get("dataset_id") or uuid.uuid4().hex
            dest_path = os.path.join(UPLOAD_FOLDER, f"{dataset_id}.csv")
            shutil.copyfile(SAMPLE_CSV_PATH, dest_path)

            processed, error = load_and_process_csv(dest_path)
            if error:
                flash(error, "error")
                return redirect(url_for("upload"))

            session["dataset_id"] = dataset_id
            session["dataset_filename"] = "sample_sales.csv"
            session["uploaded_at"] = datetime.now().strftime("%b %d, %Y at %I:%M %p")
            flash("Sample sales dataset loaded! All KPIs, statistics, charts, and AI insights are ready.", "success")
            return redirect(url_for("upload"))

        # Standard CSV file upload
        if "file" not in request.files:
            flash("No file part found in the upload request. Please select a CSV file.", "error")
            return redirect(url_for("upload"))

        file = request.files["file"]
        if not file or file.filename.strip() == "":
            flash("Please choose a CSV file before clicking Upload.", "error")
            return redirect(url_for("upload"))

        if not _allowed_file(file.filename):
            flash("Invalid file format. Please upload a .csv (Comma-Separated Values) file.", "error")
            return redirect(url_for("upload"))

        safe_name = secure_filename(file.filename) or "sales_data.csv"
        dataset_id = session.get("dataset_id") or uuid.uuid4().hex
        temp_path = os.path.join(UPLOAD_FOLDER, f"{dataset_id}_pending.csv")
        final_path = os.path.join(UPLOAD_FOLDER, f"{dataset_id}.csv")

        file.save(temp_path)
        processed, error = load_and_process_csv(temp_path)

        if error:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            flash(error, "error")
            return redirect(url_for("upload"))

        # Replace previous session file only after validation passes
        shutil.move(temp_path, final_path)
        session["dataset_id"] = dataset_id
        session["dataset_filename"] = safe_name
        session["uploaded_at"] = datetime.now().strftime("%b %d, %Y at %I:%M %p")

        flash(
            f"Successfully uploaded '{safe_name}' ({processed['valid_row_count']:,} valid records processed).",
            "success",
        )
        return redirect(url_for("upload"))

    analysis = get_active_analysis()
    return render_template("upload.html", active_page="upload", analysis=analysis)


@app.route("/dashboard")
def dashboard():
    """Interactive Business Dashboard with KPI cards and Chart.js visualizations."""
    analysis = get_active_analysis()
    return render_template("dashboard.html", active_page="dashboard", analysis=analysis)


@app.route("/statistics")
def statistics():
    """Descriptive Statistics page with Pandas & NumPy metrics and plain-English guides."""
    analysis = get_active_analysis()
    return render_template("statistics.html", active_page="statistics", analysis=analysis)


@app.route("/insights")
def insights():
    """AI-Based Business Insights and KPI explanations page."""
    analysis = get_active_analysis()
    return render_template("insights.html", active_page="insights", analysis=analysis)


@app.route("/sample-data")
def sample_data():
    """Download the realistic sample_sales.csv file."""
    if not os.path.exists(SAMPLE_CSV_PATH):
        flash("Sample dataset file was not found.", "error")
        return redirect(url_for("upload"))

    return send_file(
        SAMPLE_CSV_PATH,
        mimetype="text/csv",
        as_attachment=True,
        download_name="sample_sales.csv",
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
