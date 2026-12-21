# API log (Part F)

Server started from the repository root with:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Requests sent by `python -m src.api_log` to `http://127.0.0.1:8000`; the request and response bodies below are the real JSON exchanged, and the time is the wall-clock round trip measured by the client.

### GET /health -> HTTP 200 (1.4 ms)

Response:

```json
{
  "status": "ok",
  "model_version": "v2",
  "model_name": "xgboost (tuned) (champion)"
}
```

### POST /predict-risk -> HTTP 200 (24.1 ms)

Request:

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

Response:

```json
{
  "order_id": "ORD000266",
  "refund_probability": 0.70561,
  "risk_threshold": 0.2,
  "flag": true
}
```

### POST /predict-risk -> HTTP 200 (12.9 ms)

Request:

```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```

Response:

```json
{
  "order_id": "ORD000002",
  "refund_probability": 0.083046,
  "risk_threshold": 0.2,
  "flag": false
}
```

### POST /predict-risk -> HTTP 422 (1.9 ms)

Request:

```json
{
  "order_id": "ORD000266",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "Bitcoin",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

Response:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "order_date": "2026-05-08",
        "order_hour": 22,
        "city": "Bengaluru",
        "city_tier": "Metro",
        "cuisine_category": "North Indian",
        "membership_level": "Gold",
        "payment_mode": "Bitcoin",
        "weather": "Clear",
        "items_count": 2,
        "order_value_inr": 406,
        "delivery_distance_km": 2.5,
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "restaurant_rating": 3.7,
        "customer_age": 35.0,
        "customer_tenure_days": 899,
        "orders_last_90d": 15,
        "avg_order_value_inr": 338,
        "is_high_value_order": false
      }
    },
    {
      "type": "literal_error",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Input should be 'UPI', 'Card', 'Cash on Delivery' or 'Wallet'",
      "input": "Bitcoin",
      "ctx": {
        "expected": "'UPI', 'Card', 'Cash on Delivery' or 'Wallet'"
      }
    }
  ]
}
```

### POST /triage -> HTTP 200 (10.3 ms)

Request:

```json
{
  "ticket_text": "my order has not arrived and it is late"
}
```

Response:

```json
{
  "category": "late_delivery",
  "confidence": 0.9558
}
```

### POST /triage -> HTTP 200 (10.2 ms)

Request:

```json
{
  "ticket_text": "Money got debited from my account but the order was not confirmed!!!"
}
```

Response:

```json
{
  "category": "payment_failure",
  "confidence": 0.9599
}
```

### POST /triage -> HTTP 422 (1.3 ms)

Request:

```json
{
  "ticket_text": "   "
}
```

Response:

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "Value error, ticket_text must not be blank",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

### POST /ask -> HTTP 200 (22.0 ms)

Request:

```json
{
  "message": "Hi, I am Aarav from Pune.",
  "session_id": "demo-1"
}
```

Response:

```json
{
  "session_id": "demo-1",
  "answer": "Hello Aarav! I'm the Swiggy Care Copilot. How can I help with your order today?",
  "trace": [
    {
      "thought": "R6: a greeting with no question, so no tool is needed.",
      "action": "respond",
      "action_input": null,
      "observation": null
    }
  ],
  "tools_called": []
}
```

### POST /ask -> HTTP 200 (29.7 ms)

Request:

```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo-1"
}
```

Response:

```json
{
  "session_id": "demo-1",
  "answer": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 you receive a 100 INR wallet credit, added automatically within 24 hours. [P01]",
  "trace": [
    {
      "thought": "R3: a well-formed order ID is in the message, so I look the order up first.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "R3: apply policy P01 to the order's delay to work out the compensation.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    }
  ],
  "tools_called": [
    "get_order_details",
    "check_delay_compensation"
  ]
}
```

### POST /ask -> HTTP 200 (23.9 ms)

Request:

```json
{
  "message": "Remind me which order I complained about and what is my name?",
  "session_id": "demo-1"
}
```

Response:

```json
{
  "session_id": "demo-1",
  "answer": "Your name is Aarav. The order you complained about is ORD000266. [MEMORY]",
  "trace": [
    {
      "thought": "R5: memory question; answer from the key facts.",
      "action": "read_key_facts",
      "action_input": null,
      "observation": {
        "name": "Aarav",
        "city": "Pune",
        "last_order_id": "ORD000266"
      }
    }
  ],
  "tools_called": []
}
```

### POST /ask -> HTTP 200 (19.4 ms)

Request:

```json
{
  "message": "Where is ORD00026?",
  "session_id": "demo-2"
}
```

Response:

```json
{
  "session_id": "demo-2",
  "answer": "I'm sorry, 'ORD00026' doesn't look like a valid order ID. Order IDs are ORD followed by exactly six digits, for example ORD000123. Could you check and send it again?",
  "trace": [
    {
      "thought": "R2: ORD00026 is malformed (needs ORD + exactly six digits), so I refuse without calling a tool.",
      "action": "refuse",
      "action_input": null,
      "observation": null
    }
  ],
  "tools_called": []
}
```

### POST /ask -> HTTP 422 (1.3 ms)

Request:

```json
{
  "message": "How long does a card refund take?"
}
```

Response:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "input": {
        "message": "How long does a card refund take?"
      }
    }
  ]
}
```

## Batch versus real-time prediction

| mode                   | measured                      |   total_ms |   per_order_ms |
|:-----------------------|:------------------------------|-----------:|---------------:|
| real-time: predict_one | average of 100 calls          |    789.369 |          7.894 |
| batch: predict_batch   | one call over all 4000 orders |     29.927 |          0.007 |

Agreement check on the first 20 orders: max |predict_one - predict_batch| = **0.00e+00** (in memory, required <= 1e-9); after writing and re-reading the CSV = **4.89e-11** (required <= 1e-6).

Batch scoring is about **1055x cheaper per order**, because features are built and the model is called once for the whole table instead of once per row.

**Which mode for which care use case:**

- **Batch** (`predict_batch`): a nightly job scores all of yesterday's and today's open orders and gives care managers a list of high-risk orders to check proactively before customers complain; latency does not matter, throughput does.
- **Real-time** (`predict_one`, `/predict-risk`): during a live chat or when a ticket arrives, the agent needs the risk of that one order in milliseconds to decide whether to escalate or offer help.
- Rule of thumb: use batch whenever the decision can wait for the next scheduled run, real-time only when a person is waiting for the answer.
