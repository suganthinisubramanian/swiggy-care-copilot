"""Part A: feature engineering on the cleaned orders.

Run from the repository root:  python -m src.features
Writes data/processed/orders_features.csv.
"""
import os

import pandas as pd

from src.data import CLEAN_ORDERS, clean_orders, read_orders

FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")

DISTANCE_EDGES = [0.0, 2.0, 4.0, 7.0, 10.0, 15.0]
DISTANCE_LABELS = ["very_near", "near", "medium", "far", "very_far"]
MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}

# Every category of each nominal column, fixed so a single order produces the same columns as the full table.
NOMINAL_LEVELS = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df):
    """Take cleaned orders and return a new DataFrame of model-ready features.

    Adds date-time features (order_month, order_dayofweek, is_weekend), derived
    features (delay_min, delay_ratio, value_per_item), the binned distance_band,
    the ordinal membership_level_code (Basic < Silver < Gold) and one-hot columns
    for city_tier, cuisine_category, payment_mode and weather. customer_id,
    order_id and refund_requested (when present) are kept. No scaling is applied.
    """
    out = df.copy()
    date = pd.to_datetime(out["order_date"])
    out["order_month"] = date.dt.month
    out["order_dayofweek"] = date.dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, right=True, include_lowest=True).astype(str)
    if (out["distance_band"] == "nan").any():
        raise ValueError("delivery_distance_km outside the distance_band edges")
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_MAP).astype(int)
    if "is_high_value_order" in out:
        out["is_high_value_order"] = out["is_high_value_order"].astype(int)

    for col, levels in NOMINAL_LEVELS.items():
        for lvl in levels:
            out[f"{col}_{lvl}"] = (out[col] == lvl).astype(int)
    return out


if __name__ == "__main__":
    clean = pd.read_csv(CLEAN_ORDERS) if os.path.exists(CLEAN_ORDERS) else clean_orders(read_orders())
    feats = build_features(clean)
    feats.to_csv(FEATURES_PATH, index=False)
    print("features", feats.shape)
    print(feats["distance_band"].value_counts().sort_index())
