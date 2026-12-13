"""
Feature engineering for real-time fraud scoring.
Velocity, device fingerprint, amount anomaly, time patterns.
"""

import pandas as pd
import numpy as np
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Dict, Any, Optional


class FeatureStore:
    """
    In-memory feature store that simulates Redis-style velocity windows.
    Maintains rolling counters per user / device / IP.
    """

    def __init__(self, window_minutes: int = 60):
        self.window = timedelta(minutes=window_minutes)
        self.user_tx: Dict[str, deque] = defaultdict(deque)
        self.device_tx: Dict[str, deque] = defaultdict(deque)
        self.ip_tx: Dict[str, deque] = defaultdict(deque)
        self.user_devices: Dict[str, set] = defaultdict(set)
        self.user_amounts: Dict[str, list] = defaultdict(list)

    def _prune(self, dq: deque, now: datetime):
        while dq and (now - dq[0][0]) > self.window:
            dq.popleft()

    def update(self, user_id: str, device_id: str, ip: str, amount: float, ts: datetime):
        self._prune(self.user_tx[user_id], ts)
        self._prune(self.device_tx[device_id], ts)
        self._prune(self.ip_tx[ip], ts)

        self.user_tx[user_id].append((ts, amount))
        self.device_tx[device_id].append((ts, amount))
        self.ip_tx[ip].append((ts, amount))
        self.user_devices[user_id].add(device_id)
        self.user_amounts[user_id].append(amount)
        if len(self.user_amounts[user_id]) > 50:
            self.user_amounts[user_id] = self.user_amounts[user_id][-50:]

    def get_velocity_features(self, user_id: str, device_id: str, ip: str, amount: float, ts: datetime) -> Dict[str, float]:
        self._prune(self.user_tx[user_id], ts)
        self._prune(self.device_tx[device_id], ts)
        self._prune(self.ip_tx[ip], ts)

        user_count = len(self.user_tx[user_id])
        user_sum = sum(a for _, a in self.user_tx[user_id])
        device_count = len(self.device_tx[device_id])
        ip_count = len(self.ip_tx[ip])
        unique_devices = len(self.user_devices[user_id])

        hist = self.user_amounts[user_id]
        if len(hist) >= 3:
            mean_amt = float(np.mean(hist))
            std_amt = float(np.std(hist)) + 1e-6
            z_score = (amount - mean_amt) / std_amt
        else:
            mean_amt = amount
            z_score = 0.0

        return {
            "user_tx_count_1h": float(user_count),
            "user_amount_sum_1h": float(user_sum),
            "device_tx_count_1h": float(device_count),
            "ip_tx_count_1h": float(ip_count),
            "user_unique_devices": float(unique_devices),
            "amount_zscore": float(z_score),
            "amount": float(amount),
            "hour": float(ts.hour),
            "day_of_week": float(ts.weekday()),
            "is_night": 1.0 if ts.hour < 6 or ts.hour >= 23 else 0.0,
            "high_velocity_user": 1.0 if user_count >= 5 else 0.0,
            "high_velocity_device": 1.0 if device_count >= 4 else 0.0,
        }


def build_training_features(df: pd.DataFrame) -> pd.DataFrame:
    """Offline feature build for model training."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    store = FeatureStore(window_minutes=60)
    feature_rows = []

    for _, row in df.iterrows():
        feats = store.get_velocity_features(
            row["user_id"], row["device_id"], row["ip_address"],
            row["amount"], row["timestamp"]
        )
        feats["tx_id"] = row["tx_id"]
        feats["user_id"] = row["user_id"]
        feats["is_fraud"] = row["is_fraud"]
        feature_rows.append(feats)
        store.update(
            row["user_id"], row["device_id"], row["ip_address"],
            row["amount"], row["timestamp"]
        )

    return pd.DataFrame(feature_rows)
