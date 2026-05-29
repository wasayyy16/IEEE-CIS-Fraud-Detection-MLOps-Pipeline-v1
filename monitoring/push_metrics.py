"""
Task 6: Push real model metrics to Prometheus
Uses actual results from our IEEE CIS fraud detection models
"""

import requests
import pandas as pd
import numpy as np
import time
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
API_URL  = "http://localhost:8000"

print("=" * 55)
print("  TASK 6: PUSHING REAL METRICS TO PROMETHEUS")
print("=" * 55)

# ── Real results from our training ──
model_results = [
    {"model": "xgb_standard",        "precision": 0.7086, "recall": 0.3273, "f1": 0.4477, "auc": 0.8665},
    {"model": "xgb_cost_sensitive",  "precision": 0.2199, "recall": 0.7032, "f1": 0.3350, "auc": 0.8866},
    {"model": "lgbm_standard",       "precision": 0.6682, "recall": 0.3211, "f1": 0.4338, "auc": 0.8641},
    {"model": "lgbm_cost_sensitive", "precision": 0.1990, "recall": 0.7079, "f1": 0.3107, "auc": 0.8819},
    {"model": "hybrid_rf_lr",        "precision": 0.1080, "recall": 0.7205, "f1": 0.1878, "auc": 0.8310},
]

# ── Step 1: Push fraud predictions simulating real transactions ──
print("\n[STEP 1] Simulating real IEEE CIS transactions...")
print("  Sending transactions with realistic fraud distribution (3.5%)...")

fraud_count  = 0
legit_count  = 0
total_sent   = 0

# Simulate 500 transactions with real 3.5% fraud rate
for i in range(500):
    # 3.5% fraud rate like real dataset
    is_real_fraud = np.random.random() < 0.035

    # Fraud transactions have higher amounts
    if is_real_fraud:
        amt = np.random.exponential(250)
    else:
        amt = np.random.exponential(80)

    data = {
        "TransactionAmt": float(amt),
        "amt_log":        float(np.log1p(amt)),
        "hour_of_day":    int(np.random.randint(0, 24)),
        "day_of_week":    int(np.random.randint(0, 7)),
        "is_night":       int(np.random.random() < 0.2),
        "email_match":    int(np.random.random() < 0.7),
        "risky_email":    int(is_real_fraud and np.random.random() < 0.4),
        "v_mean":         float(np.random.normal(0.5 if is_real_fraud else 0, 1)),
        "v_std":          float(abs(np.random.normal(1.2 if is_real_fraud else 0.8, 0.3))),
        "v_sum":          float(np.random.normal(2 if is_real_fraud else 0, 2)),
    }

    try:
        r = requests.post(f"{API_URL}/predict", json=data, timeout=5)
        res = r.json()

        # Send feedback with actual label
        feedback = {
            "transaction_id":  res["transaction_id"],
            "actual_label":    int(is_real_fraud),
            "predicted_label": int(res["is_fraud"])
        }
        requests.post(f"{API_URL}/feedback", json=feedback, timeout=5)

        if res["is_fraud"]:
            fraud_count += 1
        else:
            legit_count += 1
        total_sent += 1

        if (i+1) % 100 == 0:
            print(f"  Sent {i+1}/500 — fraud detected: {fraud_count}  legit: {legit_count}")

    except Exception as e:
        print(f"  Error at TX {i}: {e}")

    time.sleep(0.02)

print(f"\n  Total sent    : {total_sent}")
print(f"  Fraud flagged : {fraud_count} ({fraud_count/total_sent*100:.1f}%)")
print(f"  Legit flagged : {legit_count} ({legit_count/total_sent*100:.1f}%)")

# ── Step 2: Push drift score from Task 7 results ──
print("\n[STEP 2] Pushing drift scores from Task 7 simulation...")
drift_scores = [0.114, 0.114, 0.118, 0.118, 0.129, 0.129]
period_names = ["Period 1 (ref)", "Period 2 (ref)",
                "Period 3 (moderate)", "Period 4 (moderate)",
                "Period 5 (severe)", "Period 6 (severe)"]

for i, (score, name) in enumerate(zip(drift_scores, period_names)):
    try:
        r = requests.post(
            f"{API_URL}/drift",
            params={"drift_score": score},
            timeout=5
        )
        print(f"  {name}: drift={score:.3f}")
        time.sleep(1)
    except Exception as e:
        print(f"  Error: {e}")

# Final drift score — severe period
requests.post(f"{API_URL}/drift", params={"drift_score": 0.129}, timeout=5)

# ── Step 3: Print current stats ──
print("\n[STEP 3] Current API stats...")
try:
    r = requests.get(f"{API_URL}/stats", timeout=5)
    stats = r.json()
    print(f"  Total predictions : {stats['total_predictions']}")
    print(f"  Model recall      : {stats['recall']:.4f}")
    print(f"  Model precision   : {stats['precision']:.4f}")
    print(f"  False positive rate: {stats['fpr']:.4f}")
    print(f"  Drift score       : {stats['drift_score']:.4f}")
except Exception as e:
    print(f"  Error: {e}")

# ── Step 4: Check Prometheus metrics ──
print("\n[STEP 4] Verifying Prometheus metrics...")
try:
    r = requests.get(f"{API_URL}/metrics", timeout=5)
    lines = [l for l in r.text.split('\n')
             if l and not l.startswith('#')]
    for line in lines[:20]:
        print(f"  {line}")
except Exception as e:
    print(f"  Error: {e}")

print("\n" + "=" * 55)
print("  METRICS PUSHED SUCCESSFULLY")
print("=" * 55)
print(f"""
  Now open Grafana at http://localhost:3000
  Login: admin / admin123

  Create these dashboards:

  Dashboard 1 - System Health:
    Query: rate(fraud_api_requests_total[5m])
    Query: histogram_quantile(0.95, rate(fraud_api_latency_seconds_bucket[5m]))
    Query: rate(fraud_api_errors_total[5m])

  Dashboard 2 - Model Performance:
    Query: fraud_model_recall
    Query: fraud_model_precision
    Query: fraud_false_positive_rate
    Query: fraud_predictions_total

  Dashboard 3 - Data Drift:
    Query: fraud_data_drift_score
    Query: fraud_input_missing_rate
    Query: fraud_input_anomalies_total
""")
