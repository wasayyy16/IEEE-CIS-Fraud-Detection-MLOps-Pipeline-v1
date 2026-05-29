"""
Task 9: Explainability
- Feature importance analysis (built-in)
- SHAP TreeExplainer: summary, bar, dependence, waterfall plots
- Answers: Why is the model predicting fraud?
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "..", "data")
MODEL_DIR  = os.path.join(BASE_DIR, "..", "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_explainability():
    print("=" * 55)
    print("  TASK 9: SHAP EXPLAINABILITY")
    print("=" * 55)

    # ── Load data and model ──
    print("\n[LOAD] Loading test data and best model...")
    X_test = pd.read_parquet(os.path.join(DATA_DIR, "X_test_sel.parquet"))
    y_test = pd.read_parquet(os.path.join(DATA_DIR, "y_test.parquet")).squeeze()

    # Clean column names to match training
    import re
    clean = lambda c: re.sub(r'[^A-Za-z0-9_]', '_', str(c))
    X_test.columns = [clean(c) for c in X_test.columns]
    X_test = X_test.astype(np.float32)

    # Load XGBoost cost-sensitive (best AUC, compatible with SHAP TreeExplainer)
    model_path = os.path.join(MODEL_DIR, "xgboost_cost-sensitive.pkl")
    model = joblib.load(model_path)
    print(f"  Model : {type(model).__name__}")
    print(f"  Samples: {len(X_test):,}")

    # Use a sample for speed
    sample_size = 2000
    X_sample = X_test.sample(sample_size, random_state=42).reset_index(drop=True)
    y_sample = y_test.sample(sample_size, random_state=42).reset_index(drop=True)

    # Fraud cases for individual explanations
    fraud_idx = y_test[y_test == 1].index[:50]
    X_fraud   = X_test.loc[fraud_idx].reset_index(drop=True)
    print(f"  Sample : {X_sample.shape}")
    print(f"  Fraud cases for force plot: {len(X_fraud)}")

    # ── 1. Built-in Feature Importance ──
    print("\n[IMPORTANCE] Built-in feature importance...")
    importance = pd.Series(
        model.feature_importances_,
        index=X_test.columns
    ).sort_values(ascending=False).head(20)

    print("\n  Top 10 features (built-in):")
    for i, (feat, score) in enumerate(importance.head(10).items()):
        print(f"  {i+1:2d}. {feat:<40} {score:.4f}")

    fig, ax = plt.subplots(figsize=(10, 7))
    importance.plot(kind="barh", ax=ax, color="#e74c3c")
    ax.invert_yaxis()
    ax.set_title("Top 20 Feature Importances - XGBoost (Task 9)", fontsize=13)
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance_builtin.png"), dpi=120)
    plt.close()
    print("  [PLOT] feature_importance_builtin.png saved")

    # ── 2. SHAP TreeExplainer ──
    print("\n[SHAP] Computing SHAP values (TreeExplainer)...")
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sample)

    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    print(f"  SHAP values shape: {shap_vals.shape}")

    # ── 3. SHAP Summary Plot (beeswarm) ──
    print("\n[SHAP] Plotting SHAP summary (beeswarm)...")
    plt.figure(figsize=(12, 9))
    shap.summary_plot(
        shap_vals, X_sample,
        plot_type="dot",
        max_display=20,
        show=False
    )
    plt.title("SHAP Summary Plot - Fraud Detection (Task 9)", fontsize=13)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "shap_summary.png"),
        dpi=120, bbox_inches="tight"
    )
    plt.close()
    print("  [PLOT] shap_summary.png saved")

    # ── 4. SHAP Bar Plot ──
    print("[SHAP] Plotting SHAP bar chart...")
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_vals, X_sample,
        plot_type="bar",
        max_display=20,
        show=False
    )
    plt.title("SHAP Mean Absolute Importance (Task 9)", fontsize=13)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "shap_bar.png"),
        dpi=120, bbox_inches="tight"
    )
    plt.close()
    print("  [PLOT] shap_bar.png saved")

    # ── 5. SHAP Dependence Plots (top 3 features) ──
    print("[SHAP] Plotting SHAP dependence plots (top 3 features)...")
    mean_shap    = np.abs(shap_vals).mean(axis=0)
    top_features = X_sample.columns[np.argsort(mean_shap)[::-1][:3]].tolist()
    print(f"  Top 3 features: {top_features}")

    for feat in top_features:
        plt.figure(figsize=(8, 5))
        shap.dependence_plot(
            feat, shap_vals, X_sample,
            interaction_index="auto",
            show=False
        )
        plt.title(f"SHAP Dependence - {feat} (Task 9)", fontsize=12)
        plt.tight_layout()
        safe = re.sub(r'[^A-Za-z0-9_]', '_', feat)
        plt.savefig(
            os.path.join(OUTPUT_DIR, f"shap_dep_{safe}.png"),
            dpi=120, bbox_inches="tight"
        )
        plt.close()
    print("  [PLOT] shap_dep_*.png saved")

    # ── 6. SHAP Waterfall Plot (single fraud case) ──
    print("[SHAP] Generating waterfall plot for a fraud case...")
    if len(X_fraud) > 0:
        fraud_sample = X_fraud.head(1).astype(np.float32)
        sv_fraud     = explainer.shap_values(fraud_sample)
        if isinstance(sv_fraud, list):
            sv_fraud = sv_fraud[1]

        base_val = explainer.expected_value
        if isinstance(base_val, list):
            base_val = base_val[1]

        plt.figure(figsize=(12, 7))
        shap.waterfall_plot(
            shap.Explanation(
                values       = sv_fraud[0],
                base_values  = base_val,
                data         = fraud_sample.iloc[0].values,
                feature_names= fraud_sample.columns.tolist()
            ),
            max_display=15,
            show=False
        )
        plt.title("SHAP Waterfall - Why this transaction is FRAUD (Task 9)",
                  fontsize=12)
        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR, "shap_waterfall_fraud.png"),
            dpi=120, bbox_inches="tight"
        )
        plt.close()
        print("  [PLOT] shap_waterfall_fraud.png saved")

    # ── 7. SHAP Importance Table ──
    shap_importance = pd.DataFrame({
        "feature":        X_sample.columns,
        "mean_abs_shap":  np.abs(shap_vals).mean(axis=0)
    }).sort_values("mean_abs_shap", ascending=False).head(20)

    print("\n" + "=" * 55)
    print("  TOP 20 FEATURES BY SHAP IMPORTANCE")
    print("=" * 55)
    print(shap_importance.to_string(index=False))
    shap_importance.to_csv(
        os.path.join(OUTPUT_DIR, "shap_importance.csv"), index=False
    )

    # ── 8. Explainability Insights ──
    top3 = shap_importance["feature"].head(3).tolist()
    print("\n" + "=" * 55)
    print("  EXPLAINABILITY INSIGHTS")
    print("=" * 55)
    print(f"""
  The model flags fraud primarily based on:

  1. {top3[0]}
     Highest mean |SHAP| value — strongest driver
     of fraud predictions across all transactions.

  2. {top3[1]}
     Second most influential feature — unusual
     values here strongly shift prediction to fraud.

  3. {top3[2]}
     Third driver — combined with features above,
     confirms the fraud pattern.

  Key insight:
  - Cost-sensitive XGBoost (scale_pos_weight=27.46)
    correctly prioritises recall (0.703) over precision
    to minimise missed fraud (false negatives).
  - SHAP makes every prediction explainable to
    auditors and regulators — not a black box.
  - Standard models have higher precision but miss
    70% of fraud cases — unacceptable for production.
    """)

    print("[DONE] Explainability complete. All plots saved to outputs/")


if __name__ == "__main__":
    run_explainability()
