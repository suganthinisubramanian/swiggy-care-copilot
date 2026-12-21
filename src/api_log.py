"""Part F: call the running API, time batch versus real-time scoring, and write docs/api_log.md.

1. Start the server in one terminal:   uvicorn app:app --host 127.0.0.1 --port 8000
2. In another terminal:               python -m src.api_log
"""
import json
import os
import time

import httpx
import numpy as np
import pandas as pd

from src.predict import predict_batch, predict_one

BASE = os.environ.get("API_URL", "http://127.0.0.1:8000")
START_CMD = "uvicorn app:app --host 127.0.0.1 --port 8000"
CLEAN = os.path.join("data", "processed", "orders_clean.csv")


def _order(row):
    d = row.drop(labels=["refund_requested"]).to_dict()
    d["order_date"] = str(d["order_date"])[:10]
    d["is_high_value_order"] = bool(d["is_high_value_order"])
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def main():
    orders = pd.read_csv(CLEAN)
    o1, o2 = _order(orders[orders.order_id == "ORD000266"].iloc[0]), _order(orders[orders.order_id == "ORD000002"].iloc[0])
    bad = dict(o1, payment_mode="Bitcoin")
    bad.pop("customer_id")
    calls = [
        ("GET", "/health", None),
        ("POST", "/predict-risk", o1),
        ("POST", "/predict-risk", o2),
        ("POST", "/predict-risk", bad),
        ("POST", "/triage", {"ticket_text": "my order has not arrived and it is late"}),
        ("POST", "/triage", {"ticket_text": "Money got debited from my account but the order was not confirmed!!!"}),
        ("POST", "/triage", {"ticket_text": "   "}),
        ("POST", "/ask", {"message": "Hi, I am Aarav from Pune.", "session_id": "demo-1"}),
        ("POST", "/ask", {"message": "My order ORD000266 was very late.", "session_id": "demo-1"}),
        ("POST", "/ask", {"message": "Remind me which order I complained about and what is my name?",
                          "session_id": "demo-1"}),
        ("POST", "/ask", {"message": "Where is ORD00026?", "session_id": "demo-2"}),
        ("POST", "/ask", {"message": "How long does a card refund take?"}),
    ]
    R = ["# API log (Part F)\n",
         "Server started from the repository root with:\n",
         f"```bash\n{START_CMD}\n```\n",
         f"Requests sent by `python -m src.api_log` to `{BASE}`; the request and response bodies below are the "
         "real JSON exchanged, and the time is the wall-clock round trip measured by the client.\n"]
    with httpx.Client(base_url=BASE, timeout=120) as c:
        c.get("/health")
        c.post("/triage", json={"ticket_text": "warm up"})  # load models once so timings show steady state
        for method, path, body in calls:
            t0 = time.perf_counter()
            r = c.get(path) if method == "GET" else c.post(path, json=body)
            ms = (time.perf_counter() - t0) * 1000
            R.append(f"### {method} {path} -> HTTP {r.status_code} ({ms:.1f} ms)\n")
            if body is not None:
                R.append("Request:\n\n```json\n" + json.dumps(body, indent=2) + "\n```\n")
            R.append("Response:\n\n```json\n" + json.dumps(r.json(), indent=2) + "\n```\n")
            print(method, path, r.status_code, f"{ms:.1f} ms")

    # ------------------------------------------------------------------ batch versus real-time
    recs = orders.drop(columns=["refund_requested"]).to_dict("records")
    predict_one(recs[0])  # warm-up (loads model and segment table)
    t0 = time.perf_counter()
    singles = [predict_one(r) for r in recs[:100]]
    one_ms = (time.perf_counter() - t0) * 1000 / 100
    t0 = time.perf_counter()
    batch = predict_batch(CLEAN, os.path.join("data", "processed", "batch_predictions.csv"))
    batch_ms = (time.perf_counter() - t0) * 1000
    diff20 = float(np.max(np.abs(np.array(singles[:20]) - batch[:20])))
    reread = pd.read_csv(os.path.join("data", "processed", "batch_predictions.csv"))
    diff_csv = float(np.max(np.abs(reread.refund_probability.to_numpy()[:20] - np.array(singles[:20]))))
    tbl = pd.DataFrame({"mode": ["real-time: predict_one", "batch: predict_batch"],
                        "measured": ["average of 100 calls", f"one call over all {len(recs)} orders"],
                        "total_ms": [one_ms * 100, batch_ms],
                        "per_order_ms": [one_ms, batch_ms / len(recs)]})
    R.append("## Batch versus real-time prediction\n")
    R.append(tbl.to_markdown(index=False, floatfmt=".3f") + "\n")
    R.append(f"Agreement check on the first 20 orders: max |predict_one - predict_batch| = **{diff20:.2e}** "
             f"(in memory, required <= 1e-9); after writing and re-reading the CSV = **{diff_csv:.2e}** "
             "(required <= 1e-6).\n")
    R.append(f"Batch scoring is about **{one_ms / (batch_ms / len(recs)):.0f}x cheaper per order**, because "
             "features are built and the model is called once for the whole table instead of once per row.\n")
    R.append("**Which mode for which care use case:**\n\n"
             "- **Batch** (`predict_batch`): a nightly job scores all of yesterday's and today's open orders and "
             "gives care managers a list of high-risk orders to check proactively before customers complain; "
             "latency does not matter, throughput does.\n"
             "- **Real-time** (`predict_one`, `/predict-risk`): during a live chat or when a ticket arrives, the "
             "agent needs the risk of that one order in milliseconds to decide whether to escalate or offer help.\n"
             "- Rule of thumb: use batch whenever the decision can wait for the next scheduled run, real-time only "
             "when a person is waiting for the answer.\n")
    with open(os.path.join("docs", "api_log.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(R))
    print(tbl, diff20, diff_csv)


if __name__ == "__main__":
    main()
