"""Part B task 1: customer segments with K-Means.

Run from the repository root:  python -m src.segments
Writes data/processed/customer_segments.csv, data/processed/orders_model.csv and
models/segmenter.pkl (fitted scaler + K-Means) and prints the K table.
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import CLEAN_ORDERS
from src.features import FEATURES_PATH, build_features

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
SEGMENTS_PATH = os.path.join("data", "processed", "customer_segments.csv")
ORDERS_MODEL_PATH = os.path.join("data", "processed", "orders_model.csv")
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")
CHOSEN_K = 3
RANDOM_STATE = 42


def customer_table(orders):
    """One row per customer_id with the three segmentation columns (customer attributes)."""
    return orders.groupby("customer_id", as_index=False)[SEG_COLS].first()


def k_scan(X, ks=range(2, 7)):
    """Inertia and silhouette score of K-Means for each K."""
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows).set_index("K")


def name_segments(profile):
    """Give each cluster a short business name from its profile (mean of the three columns)."""
    names = {}
    for seg, r in profile.iterrows():
        if r["customer_tenure_days"] < 200:
            names[seg] = "New occasional"
        elif r["avg_order_value_inr"] > 550:
            names[seg] = "Premium big-basket"
        else:
            names[seg] = "Loyal frequent"
    return names


def fit_segmenter(cust, k=CHOSEN_K):
    """Fit the scaler and K-Means on the customer table; return (scaler, kmeans, names)."""
    scaler = StandardScaler().fit(cust[SEG_COLS])
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(scaler.transform(cust[SEG_COLS]))
    prof = cust.assign(segment=km.labels_).groupby("segment")[SEG_COLS].mean()
    return scaler, km, name_segments(prof)


def assign_segment(segmenter, rows):
    """Assign segments to new rows that hold the three SEG_COLS (uses the saved scaler and K-Means)."""
    X = segmenter["scaler"].transform(pd.DataFrame(rows)[SEG_COLS])
    return segmenter["kmeans"].predict(X)


def run(write=True):
    """Run the whole segmentation step; return a dict of the tables used by the report."""
    orders = pd.read_csv(CLEAN_ORDERS)
    feats = build_features(orders)
    cust = customer_table(orders)
    X = StandardScaler().fit_transform(cust[SEG_COLS])
    scan = k_scan(X)
    scaler, km, names = fit_segmenter(cust)
    cust["segment"] = km.labels_
    model_df = feats.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    profile = model_df.groupby("segment").agg(
        customers=("customer_id", "nunique"),
        orders_last_90d=("orders_last_90d", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        customer_tenure_days=("customer_tenure_days", "mean"),
        refund_rate_pct=("refund_requested", "mean"))
    cust_prof = cust.groupby("segment")[SEG_COLS].mean()
    profile[SEG_COLS] = cust_prof[SEG_COLS]  # customer-level means, not order-weighted
    profile["refund_rate_pct"] *= 100
    profile.insert(0, "name", [names[s] for s in profile.index])
    if write:
        cust[["customer_id", "segment"]].to_csv(SEGMENTS_PATH, index=False)
        model_df.to_csv(ORDERS_MODEL_PATH, index=False)
        feats.to_csv(FEATURES_PATH, index=False)
        joblib.dump({"scaler": scaler, "kmeans": km, "names": names, "columns": SEG_COLS}, SEGMENTER_PATH)
    return {"n_customers": len(cust), "scan": scan, "profile": profile}


if __name__ == "__main__":
    res = run()
    print("customers", res["n_customers"])
    print(res["scan"])
    print(res["profile"])
