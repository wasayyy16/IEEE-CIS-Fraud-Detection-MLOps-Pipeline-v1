"""
Task 1: Kubeflow Pipeline
- Data Ingestion, Validation, Preprocessing, Feature Engineering,
  Model Training, Evaluation, Conditional Deployment
- Retry mechanisms for failed steps
- Conditional logic: deploy only if AUC > threshold
"""

import kfp
from kfp import dsl
from kfp.dsl import component, pipeline, If
from typing import NamedTuple


# ─────────────────────────────────────────────
# Component 1: Data Ingestion
# ─────────────────────────────────────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=["pandas", "pyarrow", "google-cloud-storage"]
)
def data_ingestion(
    data_path: str,
    output_dir: str,
) -> NamedTuple("Outputs", [("dataset_path", str), ("n_rows", int)]):

    import pandas as pd
    import os

    print(f"[INGEST] Loading data from {data_path}")
    tr  = pd.read_csv(os.path.join(data_path, "train_transaction.csv"))
    idf = pd.read_csv(os.path.join(data_path, "train_identity.csv"))
    df  = tr.merge(idf, on="TransactionID", how="left")

    print(f"  Merged shape : {df.shape}")
    print(f"  Fraud rate   : {df.isFraud.mean()*100:.2f}%")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "raw_data.parquet")
    df.to_parquet(out_path, index=False)
    print(f"  Saved to     : {out_path}")

    from collections import namedtuple
    return namedtuple("Outputs", ["dataset_path", "n_rows"])(out_path, len(df))


# ─────────────────────────────────────────────
# Component 2: Data Validation
# ─────────────────────────────────────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=["pandas", "pyarrow"]
)
def data_validation(
    dataset_path: str,
) -> NamedTuple("Outputs", [("is_valid", bool), ("report", str)]):

    import pandas as pd

    print(f"[VALIDATE] Validating dataset: {dataset_path}")
    df = pd.read_parquet(dataset_path)

    issues = []

    # Schema checks
    required_cols = ["TransactionID", "isFraud", "TransactionAmt",
                     "ProductCD", "TransactionDT"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")

    # Fraud column check
    if "isFraud" in df.columns:
        unique_vals = df["isFraud"].unique().tolist()
        if not all(v in [0, 1] for v in unique_vals):
            issues.append(f"isFraud has unexpected values: {unique_vals}")

    # Missing value check
    missing_rate = df.isnull().mean().max()
    if missing_rate > 0.95:
        issues.append(f"Column with {missing_rate*100:.1f}% missing values found")

    # Row count check
    if len(df) < 1000:
        issues.append(f"Too few rows: {len(df)}")

    # Fraud rate check
    fraud_rate = df["isFraud"].mean()
    if fraud_rate < 0.001 or fraud_rate > 0.5:
        issues.append(f"Unusual fraud rate: {fraud_rate*100:.2f}%")

    is_valid = len(issues) == 0
    report   = "PASSED" if is_valid else " | ".join(issues)

    print(f"  Rows         : {len(df):,}")
    print(f"  Columns      : {df.shape[1]}")
    print(f"  Fraud rate   : {fraud_rate*100:.2f}%")
    print(f"  Missing max  : {missing_rate*100:.1f}%")
    print(f"  Valid        : {is_valid}")
    print(f"  Report       : {report}")

    from collections import namedtuple
    return namedtuple("Outputs", ["is_valid", "report"])(is_valid, report)


# ─────────────────────────────────────────────
# Component 3: Data Preprocessing
# ─────────────────────────────────────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=["pandas", "pyarrow", "scikit-learn",
                         "category-encoders", "numpy"]
)
def data_preprocessing(
    dataset_path: str,
    output_dir:   str,
) -> NamedTuple("Outputs", [("train_path", str), ("test_path", str)]):

    import pandas as pd
    import numpy as np
    import os
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    print(f"[PREPROCESS] Loading {dataset_path}")
    df = pd.read_parquet(dataset_path)

    # Drop high-missing columns
    missing_rate = df.isnull().mean()
    drop_cols    = missing_rate[missing_rate > 0.9].index.tolist()
    df = df.drop(columns=drop_cols)
    print(f"  Dropped {len(drop_cols)} high-missing columns")

    # Fill missing
    num_cols = df.select_dtypes(include=np.number).columns
    num_cols = [c for c in num_cols if c not in ["TransactionID","isFraud"]]
    for col in num_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    cat_cols = df.select_dtypes(include="object").columns
    for col in cat_cols:
        df[col] = df[col].fillna("MISSING")

    print(f"  Remaining nulls: {df.isnull().sum().sum()}")

    # Split
    df = df.drop(columns=["TransactionID"])
    y  = df["isFraud"].astype(np.int8)
    X  = df.drop(columns=["isFraud"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "pp_train.parquet")
    test_path  = os.path.join(output_dir, "pp_test.parquet")

    X_train["isFraud"] = y_train.values
    X_test["isFraud"]  = y_test.values
    X_train.to_parquet(train_path)
    X_test.to_parquet(test_path)

    print(f"  Train: {X_train.shape}  Test: {X_test.shape}")

    from collections import namedtuple
    return namedtuple("Outputs", ["train_path", "test_path"])(train_path, test_path)


# ─────────────────────────────────────────────
# Component 4: Feature Engineering
# ─────────────────────────────────────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=["pandas", "pyarrow", "numpy"]
)
def feature_engineering(
    train_path: str,
    test_path:  str,
    output_dir: str,
) -> NamedTuple("Outputs", [("fe_train_path", str), ("fe_test_path", str)]):

    import pandas as pd
    import numpy as np
    import os

    print("[FEATURES] Engineering features...")

    for split, path in [("train", train_path), ("test", test_path)]:
        df = pd.read_parquet(path)

        # Time features
        if "TransactionDT" in df.columns:
            df["hour_of_day"] = (df["TransactionDT"] // 3600) % 24
            df["day_of_week"] = (df["TransactionDT"] // 86400) % 7
            df["is_night"]    = ((df["hour_of_day"] < 6) |
                                 (df["hour_of_day"] > 22)).astype(np.int8)

        # Amount features
        if "TransactionAmt" in df.columns:
            df["amt_log"]     = np.log1p(df["TransactionAmt"])
            df["amt_decimal"] = df["TransactionAmt"] - df["TransactionAmt"].astype(int)

        # Email features
        if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
            df["email_match"] = (df["P_emaildomain"] == df["R_emaildomain"]).astype(np.int8)
            risky = {"anonymous.com", "protonmail.com", "MISSING"}
            df["risky_email"] = df["P_emaildomain"].isin(risky).astype(np.int8)

        # V-feature aggregates
        v_cols = [c for c in df.columns if c.startswith("V")]
        if v_cols:
            df["v_mean"] = df[v_cols].mean(axis=1)
            df["v_std"]  = df[v_cols].std(axis=1)
            df["v_sum"]  = df[v_cols].sum(axis=1)

        os.makedirs(output_dir, exist_ok=True)
        out = os.path.join(output_dir, f"fe_{split}.parquet")
        df.to_parquet(out)
        print(f"  {split}: {df.shape} -> {out}")

    fe_train = os.path.join(output_dir, "fe_train.parquet")
    fe_test  = os.path.join(output_dir, "fe_test.parquet")

    from collections import namedtuple
    return namedtuple("Outputs", ["fe_train_path", "fe_test_path"])(fe_train, fe_test)


# ─────────────────────────────────────────────
# Component 5: Model Training
# ─────────────────────────────────────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=["pandas", "pyarrow", "numpy",
                         "scikit-learn", "xgboost", "joblib"]
)
def model_training(
    train_path:  str,
    output_dir:  str,
    n_estimators: int = 300,
    scale_pos_weight: float = 27.0,
) -> NamedTuple("Outputs", [("model_path", str)]):

    import pandas as pd
    import numpy as np
    import joblib
    import os
    import re
    from xgboost import XGBClassifier

    print("[TRAIN] Loading training data...")
    df      = pd.read_parquet(train_path)
    y_train = df["isFraud"].astype(np.int8)
    X_train = df.drop(columns=["isFraud"])

    # Clean column names
    clean = lambda c: re.sub(r'[^A-Za-z0-9_]', '_', str(c))
    X_train.columns = [clean(c) for c in X_train.columns]

    # Drop remaining object columns
    obj_cols = X_train.select_dtypes(include="object").columns.tolist()
    if obj_cols:
        X_train = X_train.drop(columns=obj_cols)

    X_train = X_train.astype(np.float32)

    print(f"  Train shape  : {X_train.shape}")
    print(f"  Fraud rate   : {y_train.mean()*100:.2f}%")
    print(f"  scale_pos_weight: {scale_pos_weight}")

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, verbose=False)
    print("  Training complete.")

    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "kfp_model.pkl")
    joblib.dump(model, model_path)
    print(f"  Model saved  : {model_path}")

    from collections import namedtuple
    return namedtuple("Outputs", ["model_path"])(model_path)


# ─────────────────────────────────────────────
# Component 6: Model Evaluation
# ─────────────────────────────────────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=["pandas", "pyarrow", "numpy",
                         "scikit-learn", "xgboost", "joblib"]
)
def model_evaluation(
    model_path: str,
    test_path:  str,
    auc_threshold: float = 0.85,
) -> NamedTuple("Outputs", [
    ("auc_roc",    float),
    ("recall",     float),
    ("precision",  float),
    ("f1",         float),
    ("deploy",     bool),
]):

    import pandas as pd
    import numpy as np
    import joblib
    import re
    from sklearn.metrics import (
        roc_auc_score, recall_score,
        precision_score, f1_score
    )

    print("[EVAL] Loading model and test data...")
    model = joblib.load(model_path)
    df    = pd.read_parquet(test_path)

    y_test = df["isFraud"].astype(np.int8)
    X_test = df.drop(columns=["isFraud"])

    clean = lambda c: re.sub(r'[^A-Za-z0-9_]', '_', str(c))
    X_test.columns = [clean(c) for c in X_test.columns]

    obj_cols = X_test.select_dtypes(include="object").columns.tolist()
    if obj_cols:
        X_test = X_test.drop(columns=obj_cols)

    X_test = X_test.astype(np.float32)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred  = (y_proba >= 0.5).astype(int)

    auc  = round(float(roc_auc_score(y_test, y_proba)), 4)
    rec  = round(float(recall_score(y_test, y_pred, zero_division=0)), 4)
    prec = round(float(precision_score(y_test, y_pred, zero_division=0)), 4)
    f1   = round(float(f1_score(y_test, y_pred, zero_division=0)), 4)

    deploy = bool(auc >= auc_threshold)

    print(f"  AUC-ROC   : {auc}")
    print(f"  Recall    : {rec}")
    print(f"  Precision : {prec}")
    print(f"  F1-Score  : {f1}")
    print(f"  Threshold : {auc_threshold}")
    print(f"  Deploy    : {deploy} ({'PASS' if deploy else 'FAIL'})")

    from collections import namedtuple
    return namedtuple("Outputs", ["auc_roc","recall","precision","f1","deploy"])(
        auc, rec, prec, f1, deploy
    )


# ─────────────────────────────────────────────
# Component 7: Conditional Deployment
# ─────────────────────────────────────────────
@component(
    base_image="python:3.10-slim",
    packages_to_install=["joblib"]
)
def deploy_model(
    model_path:  str,
    auc_roc:     float,
    recall:      float,
    deploy_dir:  str,
) -> str:

    import joblib
    import os
    import shutil
    from datetime import datetime

    print("[DEPLOY] Deploying model to production...")
    print(f"  AUC-ROC : {auc_roc}")
    print(f"  Recall  : {recall}")

    os.makedirs(deploy_dir, exist_ok=True)
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    deploy_path = os.path.join(deploy_dir, f"model_{timestamp}.pkl")
    shutil.copy(model_path, deploy_path)

    # Also copy as latest
    latest_path = os.path.join(deploy_dir, "latest_model.pkl")
    shutil.copy(model_path, latest_path)

    # Write deployment manifest
    manifest = os.path.join(deploy_dir, "deployment_manifest.txt")
    with open(manifest, "w") as f:
        f.write(f"Deployed  : {timestamp}\n")
        f.write(f"Model     : {deploy_path}\n")
        f.write(f"AUC-ROC   : {auc_roc}\n")
        f.write(f"Recall    : {recall}\n")
        f.write(f"Status    : DEPLOYED\n")

    print(f"  Deployed  : {deploy_path}")
    print(f"  Manifest  : {manifest}")
    return deploy_path


@component(base_image="python:3.10-slim")
def skip_deployment(auc_roc: float, threshold: float) -> str:
    msg = (f"[SKIP] Deployment skipped. "
           f"AUC-ROC={auc_roc} < threshold={threshold}")
    print(msg)
    return msg


# ─────────────────────────────────────────────
# Pipeline Definition
# ─────────────────────────────────────────────
@pipeline(
    name="fraud-detection-pipeline",
    description="IEEE CIS Fraud Detection — MLOps Assignment Task 1"
)
def fraud_detection_pipeline(
    data_path:        str   = "/data/ieee_cis",
    output_dir:       str   = "/pipeline/outputs",
    auc_threshold:    float = 0.85,
    n_estimators:     int   = 300,
    scale_pos_weight: float = 27.0,
):
    # ── Step 1: Data Ingestion (with retry) ──
    ingest_task = data_ingestion(
        data_path  = data_path,
        output_dir = output_dir,
    )
    ingest_task.set_retry(num_retries=3, backoff_duration="30s")
    ingest_task.set_display_name("1. Data Ingestion")
    ingest_task.set_cpu_limit("2")
    ingest_task.set_memory_limit("8G")

    # ── Step 2: Data Validation (with retry) ──
    validate_task = data_validation(
        dataset_path = ingest_task.outputs["dataset_path"],
    )
    validate_task.set_retry(num_retries=2, backoff_duration="10s")
    validate_task.set_display_name("2. Data Validation")
    validate_task.set_cpu_limit("1")
    validate_task.set_memory_limit("4G")

    # ── Step 3: Preprocessing ──
    preprocess_task = data_preprocessing(
        dataset_path = ingest_task.outputs["dataset_path"],
        output_dir   = output_dir,
    )
    preprocess_task.set_retry(num_retries=2, backoff_duration="20s")
    preprocess_task.set_display_name("3. Data Preprocessing")
    preprocess_task.set_cpu_limit("4")
    preprocess_task.set_memory_limit("16G")
    preprocess_task.after(validate_task)

    # ── Step 4: Feature Engineering ──
    fe_task = feature_engineering(
        train_path = preprocess_task.outputs["train_path"],
        test_path  = preprocess_task.outputs["test_path"],
        output_dir = output_dir,
    )
    fe_task.set_retry(num_retries=2, backoff_duration="10s")
    fe_task.set_display_name("4. Feature Engineering")
    fe_task.set_cpu_limit("4")
    fe_task.set_memory_limit("16G")

    # ── Step 5: Model Training ──
    train_task = model_training(
        train_path        = fe_task.outputs["fe_train_path"],
        output_dir        = output_dir,
        n_estimators      = n_estimators,
        scale_pos_weight  = scale_pos_weight,
    )
    train_task.set_retry(num_retries=1, backoff_duration="60s")
    train_task.set_display_name("5. Model Training")
    train_task.set_cpu_limit("8")
    train_task.set_memory_limit("32G")

    # ── Step 6: Model Evaluation ──
    eval_task = model_evaluation(
        model_path    = train_task.outputs["model_path"],
        test_path     = fe_task.outputs["fe_test_path"],
        auc_threshold = auc_threshold,
    )
    eval_task.set_retry(num_retries=2, backoff_duration="10s")
    eval_task.set_display_name("6. Model Evaluation")
    eval_task.set_cpu_limit("2")
    eval_task.set_memory_limit("8G")

    # ── Step 7: Conditional Deployment ──
    with If(eval_task.outputs["deploy"] == True):
        deploy_task = deploy_model(
            model_path = train_task.outputs["model_path"],
            auc_roc    = eval_task.outputs["auc_roc"],
            recall     = eval_task.outputs["recall"],
            deploy_dir = output_dir,
        )
        deploy_task.set_display_name("7a. Deploy Model (PASS)")

    with If(eval_task.outputs["deploy"] == False):
        skip_task = skip_deployment(
            auc_roc   = eval_task.outputs["auc_roc"],
            threshold = auc_threshold,
        )
        skip_task.set_display_name("7b. Skip Deployment (FAIL)")


# ─────────────────────────────────────────────
# Compile Pipeline
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import os

    output_file = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "fraud_pipeline.yaml"
    )

    print("=" * 55)
    print("  TASK 1: COMPILING KUBEFLOW PIPELINE")
    print("=" * 55)

    kfp.compiler.Compiler().compile(
        pipeline_func = fraud_detection_pipeline,
        package_path  = output_file,
    )

    print(f"\n  Pipeline compiled successfully!")
    print(f"  Output : {output_file}")
    print(f"\n  Pipeline steps:")
    print(f"  1. Data Ingestion     (retry=3)")
    print(f"  2. Data Validation    (retry=2)")
    print(f"  3. Data Preprocessing (retry=2)")
    print(f"  4. Feature Engineering(retry=2)")
    print(f"  5. Model Training     (retry=1)")
    print(f"  6. Model Evaluation   (retry=2)")
    print(f"  7. Conditional Deploy (AUC >= 0.85)")
    print(f"\n  To run on Kubeflow:")
    print(f"  1. minikube start --memory=8192 --cpus=4")
    print(f"  2. kubectl apply -f pipelines/k8s_setup.yaml")
    print(f"  3. Upload fraud_pipeline.yaml to Kubeflow UI")
    print(f"     http://localhost:8080")
    print(f"\n  [DONE]")
