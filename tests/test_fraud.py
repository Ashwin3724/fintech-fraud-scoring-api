"""
Tests for fraud scoring pipeline.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features import FeatureStore, build_training_features
from src.model import FraudModel, FEATURE_COLS
from data.generate_payments import generate_payments


@pytest.fixture
def small_df():
    data = {
        "tx_id": [f"t{i}" for i in range(20)],
        "user_id": ["U1"] * 10 + ["U2"] * 10,
        "device_id": ["D1"] * 8 + ["D2"] * 12,
        "ip_address": ["IP1"] * 15 + ["IP2"] * 5,
        "amount": [100, 200, 150, 300, 5000, 120, 180, 220, 90, 110,
                   80, 95, 100, 105, 110, 2000, 2500, 3000, 4000, 500],
        "channel": ["UPI"] * 20,
        "timestamp": pd.date_range("2025-01-01", periods=20, freq="min"),
        "is_fraud": [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0],
        "fraud_reason": [None] * 4 + ["amount"] + [None] * 10 + ["velocity"] * 4 + [None],
        "hour": [10] * 20,
        "day_of_week": [0] * 20
    }
    return pd.DataFrame(data)


def test_feature_store_velocity(small_df):
    store = FeatureStore(window_minutes=60)
    ts = datetime(2025, 1, 1, 12, 0)
    store.update("U1", "D1", "IP1", 100.0, ts)
    store.update("U1", "D1", "IP1", 200.0, ts)
    feats = store.get_velocity_features("U1", "D1", "IP1", 150.0, ts)
    assert feats["user_tx_count_1h"] >= 2
    assert feats["device_tx_count_1h"] >= 2
    assert "amount_zscore" in feats


def test_build_training_features(small_df):
    feat_df = build_training_features(small_df)
    assert len(feat_df) == len(small_df)
    for col in FEATURE_COLS:
        assert col in feat_df.columns
    assert "is_fraud" in feat_df.columns


def test_model_train_predict(small_df):
    feat_df = build_training_features(small_df)
    model = FraudModel()
    model.train(feat_df[FEATURE_COLS], feat_df["is_fraud"])
    assert model.trained
    sample = {c: float(feat_df[c].iloc[0]) for c in FEATURE_COLS}
    proba = model.predict_proba(sample)
    assert 0.0 <= proba <= 1.0
    reasons = model.explain(sample, top_k=3)
    assert len(reasons) <= 3


def test_generate_payments():
    df = generate_payments(n_users=50, n_transactions=200, fraud_ratio=0.05, seed=1)
    assert len(df) == 200
    assert "is_fraud" in df.columns
    assert df["is_fraud"].sum() > 0
