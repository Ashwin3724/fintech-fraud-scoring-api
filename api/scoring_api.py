"""
FastAPI real-time fraud scoring endpoint.
Simulates Redis velocity cache via in-memory FeatureStore.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from datetime import datetime
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features import FeatureStore
from src.model import FraudModel, FEATURE_COLS

app = FastAPI(
    title="Real-Time Payment Fraud Scoring API",
    description="Streaming fraud score for UPI/card payments with velocity + device features and explainable output.",
    version="1.0.0"
)

feature_store = FeatureStore(window_minutes=60)
model = FraudModel()
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "fraud_model.pkl")


class PaymentRequest(BaseModel):
    tx_id: Optional[str] = None
    user_id: str
    device_id: str
    ip_address: str
    amount: float = Field(..., gt=0)
    channel: str = "UPI"
    timestamp: Optional[str] = None


class ScoreResponse(BaseModel):
    tx_id: Optional[str]
    user_id: str
    fraud_score: float
    risk_level: str
    decision: str
    top_reasons: List[Dict[str, Any]]
    features_used: Dict[str, float]


def risk_level(score: float) -> str:
    if score >= 0.75:
        return "HIGH"
    if score >= 0.40:
        return "MEDIUM"
    return "LOW"


def decision(score: float) -> str:
    if score >= 0.75:
        return "BLOCK"
    if score >= 0.40:
        return "REVIEW"
    return "ALLOW"


@app.on_event("startup")
def load_model():
    if os.path.exists(MODEL_PATH):
        model.load(MODEL_PATH)
        print("Model loaded from", MODEL_PATH)
    else:
        print("WARNING: No trained model found. Call /train or run training script first.")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model.trained,
        "feature_store_users": len(feature_store.user_tx)
    }


@app.post("/score", response_model=ScoreResponse)
def score_payment(req: PaymentRequest):
    if not model.trained:
        raise HTTPException(status_code=503, detail="Model not trained. Run training first.")

    ts = datetime.fromisoformat(req.timestamp) if req.timestamp else datetime.utcnow()

    features = feature_store.get_velocity_features(
        req.user_id, req.device_id, req.ip_address, req.amount, ts
    )
    feature_store.update(req.user_id, req.device_id, req.ip_address, req.amount, ts)

    proba = model.predict_proba(features)
    reasons = model.explain(features, top_k=5)

    return ScoreResponse(
        tx_id=req.tx_id,
        user_id=req.user_id,
        fraud_score=round(proba, 4),
        risk_level=risk_level(proba),
        decision=decision(proba),
        top_reasons=reasons,
        features_used={k: round(v, 4) for k, v in features.items()}
    )


@app.post("/train")
def train_endpoint():
    from src.features import build_training_features
    from src.model import train_and_save
    import pandas as pd

    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "payments.csv")
    if not os.path.exists(data_path):
        raise HTTPException(status_code=404, detail="payments.csv not found. Generate data first.")

    df = pd.read_csv(data_path)
    feat_df = build_training_features(df)
    global model
    model = train_and_save(feat_df, MODEL_PATH)
    return {"status": "trained", "samples": len(feat_df), "fraud_rate": float(feat_df["is_fraud"].mean())}


@app.get("/")
def root():
    return {
        "service": "Real-Time Payment Fraud Scoring API",
        "endpoints": ["/health", "/score", "/train", "/docs"]
    }
