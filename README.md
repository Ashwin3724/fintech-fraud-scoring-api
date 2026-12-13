# Real-Time Payment Fraud Scoring API

**Streaming fraud score for UPI / card payments with velocity features, device fingerprinting, and explainable scores.**

Portfolio-ready FinTech project: FastAPI scoring service + in-memory Redis-style velocity store + XGBoost/GBM model + dark Streamlit demo.

## What It Does

- Ingests a payment event (user, device, IP, amount, channel).
- Computes real-time velocity features (1h windows on user / device / IP).
- Scores with a trained gradient boosting model.
- Returns fraud probability, risk level (LOW / MEDIUM / HIGH), decision (ALLOW / REVIEW / BLOCK), and top contributing features.

## Architecture

```
[Synthetic Payments Generator]
           |
[Feature Engineering]  src/features.py
  - offline training features
  - online FeatureStore (deque windows = Redis simulation)
           |
[FraudModel]  src/model.py  (XGBoost preferred, sklearn GBM fallback)
           |
     +-----+-----+
     |           |
[FastAPI]    [Streamlit Demo]
 /score        Live scorer +
 /train        performance charts
 /health
```

## Tech Stack

- Python 3.10+
- FastAPI + Uvicorn
- Pandas / NumPy
- Scikit-learn + XGBoost
- Streamlit + Plotly
- Pytest

No paid external services. All data synthetic.

## How to Run

```bash
cd fintech-fraud-scoring-api
pip install -r requirements.txt

# One-command demo (generates data, trains, launches Streamlit)
python main.py

# Explicit steps
python main.py --generate
python main.py --train
python main.py --test
python main.py --api          # FastAPI on :8000
streamlit run app/streamlit_demo.py
```

### Score a payment (API)

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "U00042",
    "device_id": "DEV0123",
    "ip_address": "103.45.12.88",
    "amount": 12500,
    "channel": "UPI"
  }'
```

## License

MIT — portfolio / educational use. Synthetic data only.
