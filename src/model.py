"""
Fraud scoring model: XGBoost (or sklearn fallback) with explainable outputs.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple

FEATURE_COLS = [
    "user_tx_count_1h", "user_amount_sum_1h", "device_tx_count_1h",
    "ip_tx_count_1h", "user_unique_devices", "amount_zscore",
    "amount", "hour", "day_of_week", "is_night",
    "high_velocity_user", "high_velocity_device"
]


class FraudModel:
    def __init__(self):
        self.model = None
        self.feature_cols = FEATURE_COLS
        self.trained = False
        self.feature_importance = {}

    def train(self, X: pd.DataFrame, y: pd.Series):
        try:
            from xgboost import XGBClassifier
            self.model = XGBClassifier(
                n_estimators=80,
                max_depth=4,
                learning_rate=0.1,
                scale_pos_weight=max(1, (y == 0).sum() / max(1, (y == 1).sum())),
                eval_metric="logloss",
                random_state=42,
                n_jobs=2
            )
            self.model.fit(X[self.feature_cols], y)
            self.feature_importance = dict(zip(
                self.feature_cols,
                self.model.feature_importances_.tolist()
            ))
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier
            self.model = GradientBoostingClassifier(
                n_estimators=60, max_depth=3, random_state=42
            )
            self.model.fit(X[self.feature_cols], y)
            if hasattr(self.model, "feature_importances_"):
                self.feature_importance = dict(zip(
                    self.feature_cols,
                    self.model.feature_importances_.tolist()
                ))
        self.trained = True
        return self

    def predict_proba(self, features: Dict[str, float]) -> float:
        if not self.trained:
            raise RuntimeError("Model not trained")
        row = pd.DataFrame([{c: features.get(c, 0.0) for c in self.feature_cols}])
        proba = self.model.predict_proba(row)[0][1]
        return float(proba)

    def explain(self, features: Dict[str, float], top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.feature_importance:
            return []
        contributions = []
        for col, imp in self.feature_importance.items():
            val = features.get(col, 0.0)
            score = imp * (abs(val) + 0.1)
            contributions.append({
                "feature": col,
                "value": round(val, 4),
                "importance": round(imp, 4),
                "contribution": round(score, 4)
            })
        contributions.sort(key=lambda x: x["contribution"], reverse=True)
        return contributions[:top_k]

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "feature_cols": self.feature_cols,
                "feature_importance": self.feature_importance,
                "trained": self.trained
            }, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.feature_cols = data["feature_cols"]
        self.feature_importance = data["feature_importance"]
        self.trained = data["trained"]
        return self


def train_and_save(feature_df: pd.DataFrame, model_path: str = "data/fraud_model.pkl") -> FraudModel:
    X = feature_df[FEATURE_COLS]
    y = feature_df["is_fraud"]
    model = FraudModel()
    model.train(X, y)
    model.save(model_path)
    print(f"Model trained on {len(X)} samples. Fraud rate: {y.mean():.3f}")
    print("Top features:", sorted(model.feature_importance.items(), key=lambda x: -x[1])[:5])
    return model
