"""Part E: the four tools the care agent can call. Each returns a dictionary."""
import os
import re
from functools import lru_cache

import pandas as pd

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")


@lru_cache(maxsize=1)
def _orders():
    return pd.read_csv(CLEAN_ORDERS).set_index("order_id")


def is_valid_order_id(order_id):
    """True when the ID is 'ORD' followed by exactly six digits."""
    return isinstance(order_id, str) and bool(ORDER_ID_RE.match(order_id))


def get_order_details(order_id):
    """Look an order up in data/processed/orders_clean.csv.

    Returns {order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr,
    membership_level}, or {"error": ...} when the ID is malformed (must be ORD + six digits) or not found.
    """
    if not is_valid_order_id(order_id):
        return {"error": f"Malformed order ID '{order_id}': it must be ORD followed by exactly six digits."}
    df = _orders()
    if order_id not in df.index:
        return {"error": f"Order {order_id} was not found."}
    r = df.loc[order_id]
    return {"order_id": order_id, "city": r["city"], "payment_mode": r["payment_mode"],
            "promised_eta_min": int(r["promised_eta_min"]), "actual_delivery_min": int(r["actual_delivery_min"]),
            "delay_min": int(r["actual_delivery_min"] - r["promised_eta_min"]),
            "order_value_inr": int(r["order_value_inr"]), "membership_level": r["membership_level"]}


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: delay of 60 minutes or more -> INR 100; 30 minutes or more -> INR 50;
    otherwise INR 0. Returns {order_id, delay_min, compensation_inr, policy_id} or {"error": ...}."""
    d = get_order_details(order_id)
    if "error" in d:
        return d
    delay = d["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "promised_eta_min": d["promised_eta_min"],
            "actual_delivery_min": d["actual_delivery_min"], "delay_min": delay, "compensation_inr": amount,
            "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Build the order's features with the Part A functions, score it with models/model_v2.pkl and return
    {order_id, refund_probability, risk_threshold, high_risk} or {"error": ...}."""
    from src.predict import RISK_THRESHOLD, predict_one
    if not is_valid_order_id(order_id):
        return {"error": f"Malformed order ID '{order_id}': it must be ORD followed by exactly six digits."}
    df = _orders()
    if order_id not in df.index:
        return {"error": f"Order {order_id} was not found."}
    row = df.loc[order_id].to_dict()
    row["order_id"] = order_id
    p = predict_one(row)
    return {"order_id": order_id, "refund_probability": round(p, 6), "risk_threshold": RISK_THRESHOLD,
            "high_risk": p >= RISK_THRESHOLD}


def search_policy(query):
    """Call the Part D retrieval and return the top-3 results: {query, results: [{chunk_id, text, score}]}."""
    from src.rag import retrieve
    res = retrieve(query, k=3)
    return {"query": query,
            "results": [{"chunk_id": r["chunk_id"], "text": r["text"], "score": round(r["score"], 6)} for r in res]}
