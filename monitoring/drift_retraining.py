"""
Task 7: Drift Simulation - time-based, new fraud patterns
Task 8: Intelligent Retraining Strategy - hybrid threshold + periodic
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import os
import re
import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import recall_score, precision_score, roc_auc_score
from xgboost import XGBClassifier
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from evidently.metrics import DatasetDriftMetric

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "..", "data")
MODEL_DIR  = os.path.join(BASE_DIR, "..", "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
RECALL_THRESHOLD  = 0.60
DRIFT_THRESHOLD   = 0.30
PERIODIC_INTERVAL = 2


# ─────────────────────────────────────────────
# Task 7: Time-Based Drift Simulation
# ─────────────────────────────────────────────
def simulate_drift_periods(X_ref, n_periods=6):
    """
    Simulates realistic time-based drift:
    - Periods 1-2 : reference distribution (no drift)
    - Periods 3-4 : moderate drift (amount inflation, device shifts)
    - Periods 5-6 : severe drift (new fraud patterns, feature shifts)
    """
    print("\n[DRIFT] Simulating time-based distribution drift...")
    periods = []

    for t in range(n_periods):
        X_period     = X_ref.copy()
        drift_factor = t / max(n_periods - 1, 1)

        if t < 2:
            label = f"Period {t+1} - reference"

        elif t < 4:
            # Moderate: transaction amounts shift up (inflation effect)
            amt_cols = [c for c in X_period.columns if "amt" in c.lower()]
            for col in amt_cols:
                X_period[col] = X_period[col] + drift_factor * 0.8
            label = f"Period {t+1} - moderate drift"

        else:
            # Severe: new fraud patterns emerge
            # Fraudsters change behaviour - V-feature signatures shift
            amt_cols = [c for c in X_period.columns if "amt" in c.lower()]
            v_cols   = [c for c in X_period.columns
                        if c.startswith("V") and not c.endswith("_na")][:15]

            for col in amt_cols:
                X_period[col] = X_period[col] * (1 + drift_factor * 0.5)

            # Feature importance shift - V features change distribution
            for col in v_cols:
                X_period[col] = X_period[col] + np.random.normal(
                    0, drift_factor * 0.8, len(X_period)
                )
            label = f"Period {t+1} - severe drift"

        periods.append((label, X_period))
        print(f"  {label}")

    return periods


# ─────────────────────────────────────────────
# Evidently Drift Detection
# ─────────────────────────────────────────────
def detect_drift(X_ref, X_cur):
    """Run Evidently drift report on reference vs current data."""
    num_cols   = X_ref.select_dtypes(include=np.number).columns.tolist()
    ref_sample = X_ref[num_cols].sample(
        min(300, len(X_ref)), random_state=42
    ).reset_index(drop=True)
    cur_sample = X_cur[num_cols].sample(
        min(300, len(X_cur)), random_state=42
    ).reset_index(drop=True)

    report = Report(metrics=[
        DatasetDriftMetric(),
        DataDriftPreset(stattest="ks", stattest_threshold=0.05)
    ])
    report.run(reference_data=ref_sample, current_data=cur_sample)

    result       = report.as_dict()
    drift_detect = result["metrics"][0]["result"]["dataset_drift"]
    drift_share  = result["metrics"][0]["result"]["share_of_drifted_columns"]
    return drift_detect, drift_share


# ─────────────────────────────────────────────
# Task 8: Retraining Strategy
# ─────────────────────────────────────────────
class HybridRetrainingStrategy:
    """
    Hybrid strategy:
    - Trigger if recall < RECALL_THRESHOLD  (performance-based)
    - Trigger if drift  > DRIFT_THRESHOLD   (data-based)
    - Trigger every PERIODIC_INTERVAL periods (scheduled)
    """

    def __init__(self):
        self.retrain_log  = []
        self.last_retrain = -1

    def should_retrain(self, period, recall, drift_share):
        reasons = []
        if recall < RECALL_THRESHOLD:
            reasons.append(f"recall={recall:.3f} < {RECALL_THRESHOLD}")
        if drift_share > DRIFT_THRESHOLD:
            reasons.append(f"drift={drift_share:.1%} > {DRIFT_THRESHOLD:.0%}")
        if (period - self.last_retrain) >= PERIODIC_INTERVAL:
            reasons.append(f"periodic interval ({PERIODIC_INTERVAL} periods)")
        return len(reasons) > 0, reasons

    def log(self, period, reasons, before, after):
        self.last_retrain = period
        self.retrain_log.append({
            "period":        period,
            "trigger":       " | ".join(reasons),
            "recall_before": round(before, 4),
            "recall_after":  round(after, 4),
            "improvement":   round(after - before, 4),
        })

    def summary(self):
        if not self.retrain_log:
            print("  No retraining triggered.")
            return pd.DataFrame()
        df = pd.DataFrame(self.retrain_log)
        print(df.to_string(index=False))
        return df


def retrain_model(X_new, y_new):
    """Quick retrain on new combined data."""
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=27,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=-1,
    )
    model.fit(X_new, y_new, verbose=False)
    return model


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def run_drift_and_retraining():
    print("=" * 55)
    print("  TASKS 7 & 8: DRIFT SIMULATION + RETRAINING")
    print("=" * 55)

    # Load data
    print("\n[LOAD] Loading data...")
    X_test  = pd.read_parquet(os.path.join(DATA_DIR, "X_test_sel.parquet"))
    y_test  = pd.read_parquet(os.path.join(DATA_DIR, "y_test.parquet")).squeeze()
    X_train = pd.read_parquet(os.path.join(DATA_DIR, "X_train_sel.parquet"))
    y_train = pd.read_parquet(os.path.join(DATA_DIR, "y_train.parquet")).squeeze()

    # Clean column names
    clean = lambda c: re.sub(r'[^A-Za-z0-9_]', '_', str(c))
    X_test.columns  = [clean(c) for c in X_test.columns]
    X_train.columns = [clean(c) for c in X_train.columns]
    X_test  = X_test.astype(np.float32)
    X_train = X_train.astype(np.float32)

    # Align columns
    common  = list(set(X_train.columns) & set(X_test.columns))
    X_test  = X_test[common]
    X_train = X_train[common]

    # Use test set split for drift simulation
    # Earlier half = reference (train distribution)
    # Later half   = drifted distribution
    mid   = len(X_test) // 2
    X_ref = X_test.iloc[:mid].reset_index(drop=True)
    y_ref = y_test.iloc[:mid].reset_index(drop=True)
    X_lat = X_test.iloc[mid:].reset_index(drop=True)
    y_lat = y_test.iloc[mid:].reset_index(drop=True)

    print(f"  Reference period : {X_ref.shape}")
    print(f"  Later period     : {X_lat.shape}")

    # Load best model
    model = joblib.load(os.path.join(MODEL_DIR, "xgboost_cost-sensitive.pkl"))
    print(f"  Model loaded     : {type(model).__name__}")

    # Simulate drift periods
    periods  = simulate_drift_periods(X_lat, n_periods=6)
    strategy = HybridRetrainingStrategy()

    drift_results = []
    current_model = model

    print("\n[EVAL] Evaluating each time period...")
    print("-" * 55)

    for i, (label, X_period) in enumerate(periods):
        X_period = X_period[common].astype(np.float32)
        n        = min(len(X_period), len(y_lat))
        y_period = y_lat.iloc[:n].reset_index(drop=True)
        X_period = X_period.iloc[:n]

        # Detect drift
        drift_detected, drift_share = detect_drift(X_ref, X_period)

        # Evaluate model on drifted data
        try:
            y_proba = current_model.predict_proba(X_period)[:, 1]
            y_pred  = (y_proba >= 0.5).astype(int)
            recall  = recall_score(y_period, y_pred, zero_division=0)
            auc     = roc_auc_score(y_period, y_proba)
        except Exception:
            recall, auc = 0.0, 0.0

        drift_results.append({
            "period":         label,
            "drift_detected": drift_detected,
            "drift_share":    drift_share,
            "recall":         recall,
            "auc":            auc,
        })

        print(f"\n  {label}")
        print(f"    Drift detected  : {drift_detected}"
              f"  (share={drift_share:.1%})")
        print(f"    Recall          : {recall:.4f}")
        print(f"    AUC-ROC         : {auc:.4f}")

        # Check retraining trigger
        should, reasons = strategy.should_retrain(i, recall, drift_share)
        if should:
            print(f"    [RETRAIN] Trigger: {' | '.join(reasons)}")
            before_recall = recall

            # Combine reference + recent drifted data for retraining
            X_new = pd.concat(
                [X_ref, X_period], axis=0
            ).reset_index(drop=True)
            y_new = pd.concat(
                [y_ref, y_period], axis=0
            ).reset_index(drop=True)

            current_model = retrain_model(X_new, y_new)

            # Re-evaluate after retraining
            y_proba_new  = current_model.predict_proba(X_period)[:, 1]
            after_recall = recall_score(
                y_period,
                (y_proba_new >= 0.5).astype(int),
                zero_division=0
            )
            print(f"    [RETRAIN] Recall: {before_recall:.4f}"
                  f" -> {after_recall:.4f}"
                  f" (+{after_recall - before_recall:.4f})")
            strategy.log(i, reasons, before_recall, after_recall)
            joblib.dump(
                current_model,
                os.path.join(MODEL_DIR, f"retrained_period_{i}.pkl")
            )

    # Save final retrained model
    joblib.dump(current_model, os.path.join(MODEL_DIR, "final_model.pkl"))
    print("\n  final_model.pkl saved")

    # ── Drift Timeline Plot ──
    print("\n[PLOT] Generating drift timeline chart...")
    labels   = [r["period"].split(" - ")[0] for r in drift_results]
    shares   = [r["drift_share"] for r in drift_results]
    detected = [r["drift_detected"] for r in drift_results]
    recalls  = [r["recall"] for r in drift_results]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    colors = ["#e74c3c" if d else "#2ecc71" for d in detected]
    axes[0].bar(range(len(labels)), shares, color=colors)
    axes[0].axhline(
        y=DRIFT_THRESHOLD, color="orange",
        linestyle="--", label=f"Drift threshold ({DRIFT_THRESHOLD:.0%})"
    )
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, rotation=10, fontsize=9)
    axes[0].set_ylabel("Share of Drifted Features")
    axes[0].set_title("Task 7: Feature Distribution Drift Over Time")
    axes[0].legend()
    axes[0].set_ylim(0, 1)

    axes[1].plot(range(len(labels)), recalls, "bo-", lw=2, markersize=8)
    axes[1].axhline(
        y=RECALL_THRESHOLD, color="red",
        linestyle="--", label=f"Recall threshold ({RECALL_THRESHOLD})"
    )
    axes[1].fill_between(
        range(len(labels)), recalls, RECALL_THRESHOLD,
        where=[r < RECALL_THRESHOLD for r in recalls],
        alpha=0.3, color="red", label="Below threshold"
    )
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=10, fontsize=9)
    axes[1].set_ylabel("Fraud Recall")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Task 8: Model Recall Over Time + Retraining Triggers")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "drift_timeline.png"), dpi=120)
    plt.close()
    print("  [PLOT] drift_timeline.png saved")

    # ── Retraining Summary ──
    print("\n" + "=" * 55)
    print("  TASK 8: RETRAINING LOG")
    print("=" * 55)
    retrain_df = strategy.summary()

    # ── Strategy Comparison Table ──
    print("\n" + "=" * 55)
    print("  TASK 8: RETRAINING STRATEGY COMPARISON")
    print("=" * 55)
    comparison = pd.DataFrame([
        {
            "Strategy":    "Threshold-based",
            "Trigger":     "recall<0.60 OR drift>30%",
            "Stability":   "Medium",
            "Compute":     "On-demand (low when stable)",
            "Best for":    "Dynamic fraud patterns",
        },
        {
            "Strategy":    "Periodic",
            "Trigger":     f"Every {PERIODIC_INTERVAL} periods",
            "Stability":   "High",
            "Compute":     "Predictable / scheduled",
            "Best for":    "Stable environments",
        },
        {
            "Strategy":    "Hybrid (implemented)",
            "Trigger":     "Either condition above",
            "Stability":   "High",
            "Compute":     "Balanced",
            "Best for":    "Production fraud systems",
        },
    ])
    print(comparison.to_string(index=False))
    comparison.to_csv(
        os.path.join(OUTPUT_DIR, "retraining_strategy_comparison.csv"),
        index=False
    )

    # ── Retraining Impact Plot ──
    if not retrain_df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(retrain_df))
        ax.bar(x - 0.2, retrain_df["recall_before"], 0.4,
               label="Before retraining", color="#e74c3c")
        ax.bar(x + 0.2, retrain_df["recall_after"],  0.4,
               label="After retraining",  color="#2ecc71")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"Event {i+1}" for i in x], fontsize=10
        )
        ax.set_ylim(0, 1)
        ax.set_ylabel("Fraud Recall")
        ax.set_title("Task 8: Recall Before vs After Retraining")
        ax.legend()
        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR, "retraining_impact.png"), dpi=120
        )
        plt.close()
        print("  [PLOT] retraining_impact.png saved")

    print("\n[DONE] Drift simulation and retraining complete.")
    return drift_results, retrain_df


if __name__ == "__main__":
    run_drift_and_retraining()
