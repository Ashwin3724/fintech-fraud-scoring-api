#!/usr/bin/env python3
"""
One-command entry for Real-Time Payment Fraud Scoring.
  python main.py              # train + launch Streamlit demo
  python main.py --api        # start FastAPI server
  python main.py --generate   # only generate data
  python main.py --train      # only train model
  python main.py --test       # run tests
"""

import argparse
import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))


def generate():
    from data.generate_payments import generate_payments
    generate_payments(n_users=700, n_transactions=6000, fraud_ratio=0.04)


def train():
    from src.features import build_training_features
    from src.model import train_and_save
    import pandas as pd
    path = os.path.join(ROOT, "data", "payments.csv")
    if not os.path.exists(path):
        generate()
    df = pd.read_csv(path)
    feat = build_training_features(df)
    train_and_save(feat, os.path.join(ROOT, "data", "fraud_model.pkl"))


def run_tests():
    result = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], cwd=ROOT)
    sys.exit(result.returncode)


def run_api():
    model_path = os.path.join(ROOT, "data", "fraud_model.pkl")
    if not os.path.exists(model_path):
        print("No model found. Training...")
        train()
    print("Starting FastAPI on http://0.0.0.0:8000")
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "api.scoring_api:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=ROOT
    )


def run_demo():
    data_path = os.path.join(ROOT, "data", "payments.csv")
    if not os.path.exists(data_path):
        generate()
    print("Launching Streamlit demo...")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "app/streamlit_demo.py", "--server.headless", "true"],
        cwd=ROOT
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if args.generate:
        generate()
    elif args.train:
        train()
    elif args.test:
        run_tests()
    elif args.api:
        run_api()
    else:
        run_demo()


if __name__ == "__main__":
    main()
