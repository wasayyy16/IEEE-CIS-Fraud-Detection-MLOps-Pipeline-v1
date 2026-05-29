"""
Task 5: CI/CD Data Validation Tests
Runs as part of Stage 1 - Continuous Integration
"""

import pandas as pd
import numpy as np
import os
import sys

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def test_train_file_exists():
    path = os.path.join(DATA_DIR, "X_train_sel.parquet")
    assert os.path.exists(path), f"Training file missing: {path}"
    print("  PASS: X_train_sel.parquet exists")


def test_test_file_exists():
    path = os.path.join(DATA_DIR, "X_test_sel.parquet")
    assert os.path.exists(path), f"Test file missing: {path}"
    print("  PASS: X_test_sel.parquet exists")


def test_no_missing_values():
    X = pd.read_parquet(os.path.join(DATA_DIR, "X_train_sel.parquet"))
    nulls = X.isnull().sum().sum()
    assert nulls == 0, f"Missing values found: {nulls}"
    print(f"  PASS: No missing values in training data")


def test_fraud_column_exists():
    y = pd.read_parquet(os.path.join(DATA_DIR, "y_train.parquet"))
    assert "isFraud" in y.columns, "isFraud column missing"
    print("  PASS: isFraud column exists")


def test_fraud_labels_binary():
    y = pd.read_parquet(os.path.join(DATA_DIR, "y_train.parquet")).squeeze()
    unique = set(y.unique())
    assert unique <= {0, 1}, f"Non-binary labels found: {unique}"
    print(f"  PASS: Labels are binary: {unique}")


def test_fraud_rate_reasonable():
    y = pd.read_parquet(os.path.join(DATA_DIR, "y_train.parquet")).squeeze()
    rate = y.mean()
    assert 0.001 <= rate <= 0.6, f"Unusual fraud rate: {rate*100:.2f}%"
    print(f"  PASS: Fraud rate reasonable: {rate*100:.2f}%")


def test_feature_count():
    X = pd.read_parquet(os.path.join(DATA_DIR, "X_train_sel.parquet"))
    assert X.shape[1] >= 100, f"Too few features: {X.shape[1]}"
    print(f"  PASS: Feature count OK: {X.shape[1]}")


def test_smote_file_exists():
    path = os.path.join(DATA_DIR, "X_smote.parquet")
    assert os.path.exists(path), f"SMOTE file missing: {path}"
    print("  PASS: X_smote.parquet exists")


def test_scaler_exists():
    path = os.path.join(DATA_DIR, "scaler.pkl")
    assert os.path.exists(path), f"Scaler missing: {path}"
    print("  PASS: scaler.pkl exists")


def test_row_count():
    X = pd.read_parquet(os.path.join(DATA_DIR, "X_train_sel.parquet"))
    assert len(X) >= 1000, f"Too few rows: {len(X)}"
    print(f"  PASS: Row count OK: {len(X):,}")


if __name__ == "__main__":
    print("=" * 50)
    print("  TASK 5: DATA VALIDATION CHECKS")
    print("=" * 50)

    tests = [
        test_train_file_exists,
        test_test_file_exists,
        test_no_missing_values,
        test_fraud_column_exists,
        test_fraud_labels_binary,
        test_fraud_rate_reasonable,
        test_feature_count,
        test_smote_file_exists,
        test_scaler_exists,
        test_row_count,
    ]

    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"  FAIL: {e}")
            failed += 1

    print()
    print(f"  Results: {passed} passed / {failed} failed")
    print("=" * 50)

    if failed > 0:
        sys.exit(1)
