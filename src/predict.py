"""Parts B and F: loading the refund-risk models and scoring orders.

predict_one(order_dict)            -> one cleaned order (every column except refund_requested) -> probability
predict_batch(input_csv, output_csv) -> scores a whole CSV of cleaned orders, writes probabilities and flags,
                                       and returns the probabilities as a numpy array.
"""
import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.segments import SEGMENTER_PATH, SEGMENTS_PATH, assign_segment

MODELS_DIR = "models"
DEFAULT_VERSION = "v2"
# Cheapest threshold in the Part B cost table (docs/modelling_report.md, "Decision threshold with a cost").
RISK_THRESHOLD = 0.2


@lru_cache(maxsize=None)
def load_model(version=DEFAULT_VERSION):
    """Load models/model_<version>.pkl: a dict with the fitted 'model', its 'features' and metadata."""
    path = os.path.join(MODELS_DIR, f"model_{version}.pkl")
    return joblib.load(path)


@lru_cache(maxsize=1)
def _segment_assets():
    seg = pd.read_csv(SEGMENTS_PATH).set_index("customer_id")["segment"]
    return seg.to_dict(), joblib.load(SEGMENTER_PATH)


def _feature_frame(orders, feature_cols):
    """Turn cleaned orders (DataFrame) into the model's feature matrix."""
    orders = orders.copy()
    if "is_high_value_order" not in orders:
        fence = load_model(DEFAULT_VERSION)["high_value_fence"]
        orders["is_high_value_order"] = orders["order_value_inr"] > fence
    feats = build_features(orders)
    lookup, segmenter = _segment_assets()
    seg = feats["customer_id"].map(lookup)
    missing = seg.isna()
    if missing.any():  # unseen customer: assign with the saved scaler + K-Means
        seg[missing] = assign_segment(segmenter, feats.loc[missing])
    seg = seg.astype(int)
    for k in sorted(segmenter["names"]):
        feats[f"segment_{k}"] = (seg == k).astype(int)
    return feats[feature_cols].astype(float)


def predict_proba_df(orders, version=DEFAULT_VERSION):
    """Refund probabilities for a DataFrame of cleaned orders (numpy array)."""
    bundle = load_model(version)
    X = _feature_frame(orders, bundle["features"])
    return bundle["model"].predict_proba(X)[:, 1]


def predict_one(order_dict, version=DEFAULT_VERSION):
    """Score a single cleaned order given as a dict; returns the refund probability (float)."""
    order = {k: v for k, v in order_dict.items() if k != "refund_requested"}
    return float(predict_proba_df(pd.DataFrame([order]), version)[0])


def predict_batch(input_csv, output_csv, version=DEFAULT_VERSION):
    """Score every order in input_csv, write order_id, refund_probability and risk_flag to output_csv,
    and return the probabilities as a numpy array (computed before the CSV is written)."""
    orders = pd.read_csv(input_csv)
    orders = orders.drop(columns=["refund_requested"], errors="ignore")
    proba = predict_proba_df(orders, version)
    out = pd.DataFrame({"order_id": orders["order_id"], "refund_probability": proba,
                        "risk_flag": proba >= RISK_THRESHOLD})
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out.to_csv(output_csv, index=False, float_format="%.10f")
    return proba
