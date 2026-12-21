"""Part F: FastAPI service for the Swiggy Care Copilot.

Start (from the repository root):
    uvicorn app:app --host 127.0.0.1 --port 8000

Endpoints
    GET  /health        -> status and the model version in use
    POST /predict-risk  -> refund probability, RISK_THRESHOLD and a boolean flag for one cleaned order
    POST /triage        -> ticket category and confidence (classify_ticket)
    POST /ask           -> the care agent's answer and trace; one Memory per session_id
Invalid payloads are rejected with HTTP 422 and an error body, never a crash.
"""
from typing import Literal, Optional

from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, field_validator

from src.agent import get_session, run_agent
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="1.0.0")


class Order(BaseModel):
    """A cleaned order: every column of data/processed/orders_clean.csv except refund_requested."""
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: str = Field(description="YYYY-MM-DD", pattern=r"^\d{4}-\d{2}-\d{2}$")
    order_hour: int = Field(ge=0, le=23)
    city: str
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=10, le=110)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: Optional[bool] = None


class Ticket(BaseModel):
    ticket_text: str = Field(min_length=1)

    @field_validator("ticket_text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("ticket_text must not be blank")
        return v


class AskRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)

    @field_validator("message", "session_id")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("must not be blank")
        return v


@app.get("/health")
def health():
    bundle = load_model(DEFAULT_VERSION)
    return {"status": "ok", "model_version": DEFAULT_VERSION, "model_name": bundle["name"]}


@app.post("/predict-risk")
def predict_risk(order: Order):
    data = order.model_dump()
    if data["is_high_value_order"] is None:
        data.pop("is_high_value_order")
    p = predict_one(data)
    return {"order_id": order.order_id, "refund_probability": round(p, 6), "risk_threshold": RISK_THRESHOLD,
            "flag": p >= RISK_THRESHOLD}


@app.post("/triage")
def triage(ticket: Ticket):
    category, confidence = classify_ticket(ticket.ticket_text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask")
def ask(req: AskRequest):
    res = run_agent(req.message, get_session(req.session_id))
    return jsonable_encoder({"session_id": req.session_id, "answer": res["answer"], "trace": res["trace"],
                             "tools_called": res["tools_called"]})
