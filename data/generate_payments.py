"""
Synthetic UPI / card payment generator with velocity, device, and fraud labels.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import uuid
import random
import os
import json

def generate_payments(
    n_users: int = 800,
    n_transactions: int = 8000,
    fraud_ratio: float = 0.04,
    seed: int = 42
) -> pd.DataFrame:
    np.random.seed(seed)
    random.seed(seed)

    users = [f"U{str(i).zfill(5)}" for i in range(1, n_users + 1)]
    devices = [f"DEV{str(i).zfill(4)}" for i in range(1, 350)]
    merchants = [f"MERCH{str(i).zfill(3)}" for i in range(1, 120)]
    ips = [f"103.{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(1,254)}" for _ in range(400)]

    high_risk_users = set(random.sample(users, int(n_users * 0.08)))
    high_risk_devices = set(random.sample(devices, 40))

    base_time = datetime(2025, 6, 1)
    rows = []

    for i in range(n_transactions):
        user = random.choice(users)
        is_high_risk = user in high_risk_users
        device = random.choice(list(high_risk_devices)) if is_high_risk and random.random() < 0.4 else random.choice(devices)
        merchant = random.choice(merchants)
        ip = random.choice(ips)
        amount = round(np.random.lognormal(mean=5.2, sigma=1.1), 2)
        if amount > 80000:
            amount = round(amount / 5, 2)

        ts = base_time + timedelta(minutes=random.randint(0, 60 * 24 * 60))
        channel = random.choices(["UPI", "CARD", "WALLET"], weights=[0.55, 0.35, 0.10])[0]

        is_fraud = 0
        fraud_reason = None
        if is_high_risk and random.random() < 0.25:
            is_fraud = 1
            fraud_reason = random.choice(["velocity", "device_abuse", "amount_anomaly", "new_device"])
        elif random.random() < fraud_ratio * 0.6:
            is_fraud = 1
            fraud_reason = random.choice(["velocity", "geo_mismatch", "amount_anomaly"])

        if is_fraud and fraud_reason == "velocity":
            amount = round(random.uniform(2000, 25000), 2)

        rows.append({
            "tx_id": str(uuid.uuid4())[:10],
            "user_id": user,
            "device_id": device,
            "merchant_id": merchant,
            "ip_address": ip,
            "amount": amount,
            "channel": channel,
            "timestamp": ts.isoformat(),
            "is_fraud": is_fraud,
            "fraud_reason": fraud_reason,
            "hour": ts.hour,
            "day_of_week": ts.weekday()
        })

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    out_path = os.path.join(os.path.dirname(__file__), "payments.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} payments ({df['is_fraud'].sum()} fraud). Saved to {out_path}")
    return df


if __name__ == "__main__":
    generate_payments()
