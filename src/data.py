"""Part A: loading, auditing and cleaning the raw order and ticket data.

Run from the repository root:  python -m src.data
It prints the audit and the cleaning summary, writes docs/data_audit.md and
data/processed/orders_clean.csv.
"""
import os

import numpy as np
import pandas as pd

RAW_ORDERS = os.path.join("data", "raw", "orders.csv")
RAW_TICKETS = os.path.join("data", "raw", "tickets.csv")
CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
DATE_FORMAT = "%d-%m-%Y"
NUMERIC_AUDIT_COLS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def read_orders(path=RAW_ORDERS):
    """Read the raw orders CSV into a DataFrame (no cleaning)."""
    return pd.read_csv(path)


def read_tickets(path=RAW_TICKETS):
    """Read the raw tickets CSV into a DataFrame (no cleaning)."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return a dictionary describing the raw orders.

    Keys: shape, dtypes (Series), missing (Series), n_duplicates (int),
    describe (DataFrame of df.describe() over numeric columns).
    """
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "n_duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_bounds(s, k=1.5):
    """Return (lower, upper) Tukey fences for a numeric Series."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def clean_orders(df):
    """Clean the raw orders.

    1. Remove exact duplicate rows, keeping the first occurrence.
    2. Parse order_date (text DD-MM-YYYY) into a datetime with an explicit format.
    3. Fill missing restaurant_rating and customer_age with the column median.
    4. Add is_high_value_order: True when order_value_inr is above the IQR upper fence.
       Outliers are flagged, never deleted.
    Returns a new DataFrame with 4,000 rows, no missing values and unique order_id.
    """
    out = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    for col in ["restaurant_rating", "customer_age"]:
        out[col] = out[col].fillna(out[col].median())
    _, upper = iqr_bounds(out["order_value_inr"])
    out["is_high_value_order"] = out["order_value_inr"] > upper
    assert out["order_id"].is_unique
    assert not out.isna().any().any()
    return out


def _md(df, index=True, floatfmt=".3f"):
    return df.to_markdown(index=index, floatfmt=floatfmt)


def write_audit_report(raw, clean, path=os.path.join("docs", "data_audit.md")):
    """Write docs/data_audit.md from the audit of the raw file and the cleaned table."""
    from src.features import DISTANCE_EDGES, DISTANCE_LABELS, MEMBERSHIP_MAP

    a = audit_orders(raw)
    dedup = raw.drop_duplicates()
    col_table = pd.DataFrame({
        "dtype": a["dtypes"],
        "missing_raw": a["missing"],
        "missing_after_dedup": dedup.isna().sum(),
    })
    lo, hi = iqr_bounds(dedup["order_value_inr"])
    n_hv = int(clean["is_high_value_order"].sum())
    med_rating = dedup["restaurant_rating"].median()
    med_age = dedup["customer_age"].median()
    lines = [
        "# Data audit (Part A)",
        "",
        "All numbers below are produced by `python -m src.data` on the committed `data/raw/orders.csv`.",
        "",
        "## Raw file",
        "",
        f"- Shape: **{a['shape'][0]} rows x {a['shape'][1]} columns**",
        f"- Fully duplicated rows: **{a['n_duplicates']}**",
        f"- Unique orders after removing duplicates: **{len(dedup)}**, distinct customers: **{dedup.customer_id.nunique()}**",
        f"- Refund rate on unique orders: **{dedup.refund_requested.mean() * 100:.3f} percent** "
        f"({int(dedup.refund_requested.sum())} of {len(dedup)})",
        "",
        "## Data type and missing values per column",
        "",
        _md(col_table),
        "",
        "## `df.describe()` of the numeric columns (raw file)",
        "",
        _md(a["describe"].T, floatfmt=".2f"),
        "",
        "## Cleaning choices",
        "",
        f"1. **Duplicates.** The {a['n_duplicates']} exact duplicate rows are removed with "
        "`drop_duplicates(keep='first')`. They are copies of the same order_id with identical values, so keeping them "
        "would double-count those orders in every statistic and could leak the same order into both train and test.",
        "2. **Dates.** `order_date` is text in `DD-MM-YYYY` form. It is parsed with the explicit format "
        "`%d-%m-%Y`; letting pandas guess could swap day and month for days 1 to 12.",
        f"3. **restaurant_rating** ({int(dedup.restaurant_rating.isna().sum())} missing after de-duplication) is filled with "
        f"the **median ({med_rating:.1f})**. Ratings are bounded (2.5 to 5.0) and clipped at both ends, so the median is "
        "robust to the pile-up at the bounds, and it is the value a typical restaurant has.",
        f"4. **customer_age** ({int(dedup.customer_age.isna().sum())} missing after de-duplication) is filled with the "
        f"**median ({med_age:.0f})**. Age is a whole-number attribute that is roughly uniform from 18 to 65; the median "
        "keeps the fill inside the real range and is not pulled by extreme values. Age is only about 5 percent missing, "
        "so the choice has little influence on the models.",
        f"5. **Outliers in order_value_inr.** The IQR rule (Q1 - 1.5 x IQR = {lo:.1f}, Q3 + 1.5 x IQR = {hi:.1f}) marks "
        f"**{n_hv}** orders above the upper fence in the new boolean column `is_high_value_order`; none are below the "
        "lower fence. This is far more than the 8 injected extreme values, which is expected: order values are "
        "log-normal (right-skewed), so the IQR rule also flags genuine large orders from high-spending customers. "
        "Deleting them would be **wrong**, because they are real orders with real refund outcomes, and the model must "
        "score such orders in production. Flagging keeps the information and lets later models use it.",
        "",
        f"The cleaned table has **{len(clean)} rows**, **{int(clean.isna().sum().sum())} missing values** and "
        f"unique order_id = **{clean.order_id.is_unique}**. It is saved to `data/processed/orders_clean.csv`.",
        "",
        "## Feature engineering notes (`src/features.py`)",
        "",
        f"- **distance_band** edges (km): `{DISTANCE_EDGES}` with labels `{DISTANCE_LABELS}`. The raw distance is "
        "clipped to 0.4 to 14 km by the generator, so every row lands in a band (checked in code).",
        f"- **membership_level_code** uses the explicit mapping `{MEMBERSHIP_MAP}`. An alphabetical integer encoding "
        "would give Basic=0, Gold=1, Silver=2, which puts Gold *between* Basic and Silver. A model reading the code as a "
        "number would then learn a wrong order, so the mapping must follow the business order Basic < Silver < Gold.",
        "- **No scaling in `build_features`.** Scaling is fitted later inside the Part B modelling pipeline on the "
        "training rows only, so the test rows never influence the scaler's mean and standard deviation and the test "
        "score stays honest.",
        "- **Known simplification:** the cleaning statistics (medians, IQR fences) in Part A and the K-Means "
        "segmentation in Part B are computed on all rows by design, before the train/test split. This leaks a very "
        "small amount of information about the test rows into those features and is accepted as a known simplification.",
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    raw = read_orders()
    a = audit_orders(raw)
    print("raw shape", a["shape"], "duplicates", a["n_duplicates"])
    print(a["missing"][a["missing"] > 0])
    tickets = read_tickets()
    print("tickets", tickets.shape)
    clean = clean_orders(raw)
    os.makedirs(os.path.dirname(CLEAN_ORDERS), exist_ok=True)
    clean.to_csv(CLEAN_ORDERS, index=False)
    print("clean shape", clean.shape, "missing", int(clean.isna().sum().sum()),
          "high value", int(clean.is_high_value_order.sum()))
    write_audit_report(raw, clean)
