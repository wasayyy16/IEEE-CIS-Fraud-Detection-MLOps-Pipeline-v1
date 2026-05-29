"""
Task 3: Model Complexity
Task 4: Cost-Sensitive Learning
- XGBoost (standard + cost-sensitive)
- LightGBM (standard + cost-sensitive)
- Hybrid model: Random Forest + Logistic Regression
- Evaluation: Precision, Recall, F1, AUC-ROC, Confusion Matrix
- Business impact analysis (Task 4)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
    classification_report, roc_curve,
    precision_recall_curve
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "..", "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42


# ─────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────
def load_data(strategy="smote"):
    print(f"[LOAD] Loading data (strategy={strategy})...")
    X_test  = pd.read_parquet(os.path.join(DATA_DIR, "X_test_sel.parquet"))
    y_test  = pd.read_parquet(os.path.join(DATA_DIR, "y_test.parquet")).squeeze()

    if strategy == "smote":
        X_train = pd.read_parquet(os.path.join(DATA_DIR, "X_smote.parquet"))
        y_train = pd.read_parquet(os.path.join(DATA_DIR, "y_smote.parquet")).squeeze()
    elif strategy == "under":
        X_train = pd.read_parquet(os.path.join(DATA_DIR, "X_under.parquet"))
        y_train = pd.read_parquet(os.path.join(DATA_DIR, "y_under.parquet")).squeeze()
    else:
        X_train = pd.read_parquet(os.path.join(DATA_DIR, "X_train_sel.parquet"))
        y_train = pd.read_parquet(os.path.join(DATA_DIR, "y_train.parquet")).squeeze()

    common  = list(set(X_train.columns) & set(X_test.columns))
    X_train = X_train[common].astype(np.float32)
    X_test  = X_test[common].astype(np.float32)

    # Clean column names — LightGBM rejects special JSON characters
    import re
    clean = lambda c: re.sub(r'[^A-Za-z0-9_]', '_', str(c))
    X_train.columns = [clean(c) for c in X_train.columns]
    X_test.columns  = [clean(c) for c in X_test.columns]

    print(f"  Train: {X_train.shape}  fraud={y_train.mean()*100:.2f}%")
    print(f"  Test : {X_test.shape}   fraud={y_test.mean()*100:.2f}%")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────
def evaluate(name, model, X_test, y_test, threshold=0.5):
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred  = (y_proba >= threshold).astype(int)

    metrics = {
        "model":     name,
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "auc_roc":   round(roc_auc_score(y_test, y_proba), 4),
    }

    print(f"\n  [{name}]")
    print(f"    Precision : {metrics['precision']}")
    print(f"    Recall    : {metrics['recall']}")
    print(f"    F1-Score  : {metrics['f1']}")
    print(f"    AUC-ROC   : {metrics['auc_roc']}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Legit','Fraud'])}")

    cm  = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax,
                xticklabels=["Legit","Fraud"],
                yticklabels=["Legit","Fraud"])
    ax.set_title(f"Confusion Matrix - {name}", fontsize=12)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    fname = name.replace(" ","_").replace("+","").lower()
    plt.savefig(os.path.join(OUTPUT_DIR, f"cm_{fname}.png"), dpi=120)
    plt.close()

    return metrics, y_proba


# ─────────────────────────────────────────────
# ROC + PR Curves
# ─────────────────────────────────────────────
def plot_curves(all_probas, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, proba in all_probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.3f})")

    axes[0].plot([0,1],[0,1],"k--", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curves - All Models (Task 3)")
    axes[0].legend(fontsize=7)

    for name, proba in all_probas.items():
        prec, rec, _ = precision_recall_curve(y_test, proba)
        axes[1].plot(rec, prec, lw=2, label=name)

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curves - All Models (Task 3)")
    axes[1].legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_pr_curves.png"), dpi=120)
    plt.close()
    print("\n[PLOT] ROC and PR curves saved to outputs/")


# ─────────────────────────────────────────────
# Task 3: XGBoost
# ─────────────────────────────────────────────
def train_xgboost(X_train, y_train, cost_sensitive=False):
    ratio  = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    weight = float(ratio) if cost_sensitive else 1.0
    print(f"  scale_pos_weight = {weight:.2f}")
    model  = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=weight,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, verbose=False)
    return model


# ─────────────────────────────────────────────
# Task 3: LightGBM
# ─────────────────────────────────────────────
def train_lightgbm(X_train, y_train, cost_sensitive=False):
    ratio  = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    weight = float(ratio) if cost_sensitive else 1.0
    print(f"  scale_pos_weight = {weight:.2f}")
    model  = LGBMClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=weight,
        random_state=RANDOM_STATE,
        verbose=-1,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


# ─────────────────────────────────────────────
# Task 3: Hybrid (RF + LR)
# ─────────────────────────────────────────────
def train_hybrid(X_train, y_train):
    print("  Step 1: Random Forest feature selection...")
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    selector = SelectFromModel(rf, prefit=True, max_features=50, threshold="mean")
    X_sel    = selector.transform(X_train)
    print(f"  Selected {X_sel.shape[1]} features")

    print("  Step 2: Logistic Regression on selected features...")
    lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        solver="lbfgs",
        n_jobs=-1,
    )
    lr.fit(X_sel, y_train)
    pipe = Pipeline([("selector", selector), ("classifier", lr)])
    return pipe


# ─────────────────────────────────────────────
# Task 4: Business Impact Analysis
# ─────────────────────────────────────────────
def business_impact(results_df):
    print("\n" + "=" * 55)
    print("  TASK 4: BUSINESS IMPACT ANALYSIS")
    print("=" * 55)
    print("  Assumptions:")
    print("  - False Negative cost = $500 (missed fraud)")
    print("  - False Positive cost = $10  (investigation)")

    FN_COST = 500
    FP_COST = 10
    N_FRAUD = 1000
    N_LEGIT = 28000

    rows = []
    for _, row in results_df.iterrows():
        tp    = int(row["recall"] * N_FRAUD)
        fn    = N_FRAUD - tp
        fp    = int((1 - row["precision"]) / max(row["precision"], 1e-6) * tp)
        total = fn * FN_COST + fp * FP_COST
        rows.append({
            "Model":          row["model"],
            "Recall":         row["recall"],
            "Precision":      row["precision"],
            "FN (missed)":    fn,
            "FP (alarms)":    fp,
            "FN Cost ($)":    fn * FN_COST,
            "FP Cost ($)":    fp * FP_COST,
            "Total Cost ($)": total,
        })

    impact_df = pd.DataFrame(rows).sort_values("Total Cost ($)")
    print("\n" + impact_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(12, 5))
    x     = np.arange(len(impact_df))
    width = 0.35
    ax.bar(x - width/2, impact_df["FN Cost ($)"], width,
           label="FN Cost (missed fraud)", color="#e74c3c")
    ax.bar(x + width/2, impact_df["FP Cost ($)"], width,
           label="FP Cost (false alarms)", color="#f39c12")
    ax.set_xticks(x)
    ax.set_xticklabels(impact_df["Model"], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Cost ($)")
    ax.set_title("Task 4: Business Impact - FN vs FP Costs per Model")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "business_impact.png"), dpi=120)
    plt.close()
    print("\n[PLOT] Business impact chart saved to outputs/")
    impact_df.to_csv(os.path.join(OUTPUT_DIR, "business_impact.csv"), index=False)
    return impact_df


# ─────────────────────────────────────────────
# Task 2: Imbalance Comparison
# ─────────────────────────────────────────────
def compare_imbalance(X_test, y_test):
    print("\n" + "=" * 55)
    print("  TASK 2: IMBALANCE STRATEGY COMPARISON")
    print("=" * 55)

    rows = []
    for label, strat in [("SMOTE", "smote"), ("Undersampling", "under")]:
        X_tr, _, y_tr, _ = load_data(strat)
        model = train_xgboost(X_tr, y_tr, cost_sensitive=False)
        metrics, _ = evaluate(f"XGB-{label}", model, X_test, y_test)
        metrics["strategy"] = label
        rows.append(metrics)

    comp_df = pd.DataFrame(rows)[["strategy","precision","recall","f1","auc_roc"]]
    print("\nImbalance Strategy Comparison (XGBoost):")
    print(comp_df.to_string(index=False))

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for i, metric in enumerate(["precision","recall","f1","auc_roc"]):
        axes[i].bar(comp_df["strategy"], comp_df[metric],
                    color=["#3498db","#2ecc71"])
        axes[i].set_title(metric.upper(), fontsize=10)
        axes[i].set_ylim(0, 1)
        for j, v in enumerate(comp_df[metric]):
            axes[i].text(j, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.suptitle("Task 2: SMOTE vs Undersampling Comparison", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "imbalance_comparison.png"), dpi=120)
    plt.close()
    print("[PLOT] Imbalance comparison chart saved to outputs/")
    return comp_df


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def run_training():
    print("=" * 55)
    print("  TASKS 3 & 4: MODEL TRAINING")
    print("=" * 55)

    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment("fraud_detection")

    X_train, X_test, y_train, y_test = load_data("smote")

    all_metrics = []
    all_probas  = {}

    # Gradient boosting models
    # Load raw imbalanced data for cost-sensitive models
    X_raw, X_test_raw, y_raw, _ = load_data("raw")

    models_to_train = [
        ("XGBoost Standard",        lambda: train_xgboost(X_train, y_train, False)),
        ("XGBoost Cost-Sensitive",  lambda: train_xgboost(X_raw,   y_raw,   True)),
        ("LightGBM Standard",       lambda: train_lightgbm(X_train, y_train, False)),
        ("LightGBM Cost-Sensitive", lambda: train_lightgbm(X_raw,   y_raw,   True)),
    ]

    print("\n--- Training gradient boosting models ---")
    for name, train_fn in models_to_train:
        print(f"\n  Training: {name} ...")
        with mlflow.start_run(run_name=name):
            model          = train_fn()
            metrics, proba = evaluate(name, model, X_test, y_test)
            all_metrics.append(metrics)
            all_probas[name] = proba
            mlflow.log_metrics({k: v for k, v in metrics.items() if k != "model"})
            fname = name.replace(" ", "_").lower()
            joblib.dump(model, os.path.join(BASE_DIR, f"{fname}.pkl"))
            print(f"  Saved: {fname}.pkl")

    # Hybrid model
    print("\n--- Training hybrid model (RF + LR) ---")
    with mlflow.start_run(run_name="Hybrid RF+LR"):
        pipe           = train_hybrid(X_train, y_train)
        metrics, proba = evaluate("Hybrid RF+LR", pipe, X_test, y_test)
        all_metrics.append(metrics)
        all_probas["Hybrid RF+LR"] = proba
        mlflow.log_metrics({k: v for k, v in metrics.items() if k != "model"})
        joblib.dump(pipe, os.path.join(BASE_DIR, "hybrid_rf_lr.pkl"))
        print("  Saved: hybrid_rf_lr.pkl")

    # Save best model by recall
    results_df = pd.DataFrame(all_metrics)
    best_name  = results_df.loc[results_df["recall"].idxmax(), "model"]
    best_file  = best_name.replace(" ", "_").replace("+", "").lower() + ".pkl"
    best_model = joblib.load(os.path.join(BASE_DIR, best_file))
    joblib.dump(best_model, os.path.join(BASE_DIR, "best_model.pkl"))
    print(f"\n  [BEST] {best_name} saved as best_model.pkl")

    # All plots
    plot_curves(all_probas, y_test)
    business_impact(results_df)
    compare_imbalance(X_test, y_test)

    # Final summary
    print("\n" + "=" * 55)
    print("  RESULTS SUMMARY")
    print("=" * 55)
    print(results_df[["model","precision","recall","f1","auc_roc"]].to_string(index=False))
    results_df.to_csv(os.path.join(OUTPUT_DIR, "model_results.csv"), index=False)
    print("\n[DONE] Training complete. Check outputs/ for all plots.")

    return best_model, results_df


if __name__ == "__main__":
    run_training()
