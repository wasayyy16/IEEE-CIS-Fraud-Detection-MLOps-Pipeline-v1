"""
Task 2: Data Challenges Handling
Dataset: IEEE CIS Fraud Detection (real Kaggle data)
- Merges transaction + identity files
- Advanced missing value handling
- High-cardinality categorical encoding (target encoding)
- Class imbalance: SMOTE vs Undersampling comparison
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from category_encoders import TargetEncoder
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = BASE_DIR


# ─────────────────────────────────────────────
# 1. Load & Merge Real IEEE CIS Dataset
# ─────────────────────────────────────────────
def load_data():
    print("[LOAD] Reading IEEE CIS dataset files...")
    tr  = pd.read_csv(os.path.join(DATA_DIR, "train_transaction.csv"))
    idf = pd.read_csv(os.path.join(DATA_DIR, "train_identity.csv"))
    print(f"  Transaction shape : {tr.shape}")
    print(f"  Identity shape    : {idf.shape}")
    df = tr.merge(idf, on="TransactionID", how="left")
    print(f"  Merged shape      : {df.shape}")
    print(f"  Fraud rate        : {df.isFraud.mean()*100:.2f}%")
    print(f"  Missing cells     : {df.isnull().sum().sum():,}")
    return df


# ─────────────────────────────────────────────
# 2. Reduce Memory Usage
# ─────────────────────────────────────────────
def reduce_memory(df):
    print("\n[MEMORY] Reducing memory usage...")
    before = df.memory_usage(deep=True).sum() / 1024**2
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    after = df.memory_usage(deep=True).sum() / 1024**2
    print(f"  Before: {before:.1f} MB  ->  After: {after:.1f} MB")
    return df


# ─────────────────────────────────────────────
# 3. Drop High-Missing Columns
# ─────────────────────────────────────────────
def drop_high_missing(df, threshold=0.9):
    print(f"\n[MISSING] Dropping columns with >{threshold*100:.0f}% missing...")
    missing_rate = df.isnull().mean()
    drop_cols    = missing_rate[missing_rate > threshold].index.tolist()
    df = df.drop(columns=drop_cols)
    print(f"  Dropped          : {len(drop_cols)} columns")
    print(f"  Remaining columns: {df.shape[1]}")
    return df


# ─────────────────────────────────────────────
# 4. Advanced Missing Value Handling
# ─────────────────────────────────────────────
def handle_missing_values(df):
    print("\n[MISSING] Advanced missing value handling...")
    num_cols = [c for c in df.select_dtypes(include=np.number).columns
                if c not in ["TransactionID", "isFraud"]]
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    # Numeric: median imputation + missingness indicator flag
    for col in num_cols:
        if df[col].isnull().any():
            df[f"{col}_na"] = df[col].isnull().astype(np.int8)
            df[col] = df[col].fillna(df[col].median())

    # Categorical: explicit MISSING label
    for col in cat_cols:
        df[col] = df[col].fillna("MISSING")

    print(f"  Remaining nulls: {df.isnull().sum().sum()}")
    return df


# ─────────────────────────────────────────────
# 5. Feature Engineering
# ─────────────────────────────────────────────
def feature_engineering(df):
    print("\n[FEATURES] Engineering new features...")

    # Time features
    df["hour_of_day"] = (df["TransactionDT"] // 3600) % 24
    df["day_of_week"] = (df["TransactionDT"] // (3600 * 24)) % 7
    df["is_night"]    = ((df["hour_of_day"] < 6) | (df["hour_of_day"] > 22)).astype(np.int8)

    # Amount features
    df["amt_log"]     = np.log1p(df["TransactionAmt"])
    df["amt_decimal"] = df["TransactionAmt"] - df["TransactionAmt"].astype(int)

    # Email features
    df["email_match"] = (df["P_emaildomain"] == df["R_emaildomain"]).astype(np.int8)
    risky_domains     = {"anonymous.com", "protonmail.com", "MISSING"}
    df["risky_email"] = df["P_emaildomain"].isin(risky_domains).astype(np.int8)

    # Card combo feature
    df["card_combo"] = df["card1"].astype(str) + "_" + df["card2"].astype(str)

    # V-feature aggregates (V1-V339)
    v_cols       = [c for c in df.columns if c.startswith("V")]
    df["v_mean"] = df[v_cols].mean(axis=1)
    df["v_std"]  = df[v_cols].std(axis=1)
    df["v_sum"]  = df[v_cols].sum(axis=1)

    print(f"  Total features after engineering: {df.shape[1]}")
    return df


# ─────────────────────────────────────────────
# 6. Encode Categoricals
# ─────────────────────────────────────────────
def encode_categoricals(X_train, X_test, y_train):
    print("\n[ENCODE] Encoding categorical features...")
    cat_cols  = X_train.select_dtypes(include="object").columns.tolist()
    high_card = [c for c in cat_cols if X_train[c].nunique() > 10]
    low_card  = [c for c in cat_cols if X_train[c].nunique() <= 10]

    te = None
    if high_card:
        print(f"  Target-encoding  : {high_card}")
        te = TargetEncoder(cols=high_card, smoothing=10)
        X_train[high_card] = te.fit_transform(X_train[high_card], y_train)
        X_test[high_card]  = te.transform(X_test[high_card])

    if low_card:
        print(f"  One-hot-encoding : {low_card}")
        X_train = pd.get_dummies(X_train, columns=low_card, drop_first=True)
        X_test  = pd.get_dummies(X_test,  columns=low_card, drop_first=True)
        X_test  = X_test.reindex(columns=X_train.columns, fill_value=0)

    return X_train, X_test, te


# ─────────────────────────────────────────────
# 7. Feature Selection (variance filter)
# ─────────────────────────────────────────────
def select_features(X_train, X_test):
    print("\n[REDUCE] Variance threshold feature selection...")
    selector    = VarianceThreshold(threshold=0.01)
    X_train_sel = pd.DataFrame(
        selector.fit_transform(X_train),
        columns=X_train.columns[selector.get_support()]
    )
    X_test_sel  = pd.DataFrame(
        selector.transform(X_test),
        columns=X_train.columns[selector.get_support()]
    )
    print(f"  Before: {X_train.shape[1]} features")
    print(f"  After : {X_train_sel.shape[1]} features")
    joblib.dump(selector, os.path.join(DATA_DIR, "feature_selector.pkl"))
    return X_train_sel, X_test_sel


# ─────────────────────────────────────────────
# 8. Class Imbalance — Strategy 1: SMOTE
# ─────────────────────────────────────────────
def apply_smote(X_train, y_train, sample_size=80000):
    print("\n[IMBALANCE] Strategy 1: SMOTE oversampling...")

    # Sample first to avoid RAM kill
    print(f"  Sampling {sample_size:,} rows for SMOTE (RAM constraint)...")
    sss      = StratifiedShuffleSplit(n_splits=1, train_size=sample_size,
                                      random_state=RANDOM_STATE)
    idx, _   = next(sss.split(X_train, y_train))
    X_sample = X_train.iloc[idx]
    y_sample = y_train.iloc[idx]
    print(f"  Sample: {X_sample.shape}  fraud={y_sample.mean()*100:.2f}%")

    before = dict(pd.Series(y_sample).value_counts().sort_index())
    sm     = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    X_res, y_res = sm.fit_resample(X_sample, y_sample)
    after  = dict(pd.Series(y_res).value_counts().sort_index())

    print(f"  Before : {before}")
    print(f"  After  : {after}")
    return X_res, y_res


# ─────────────────────────────────────────────
# 9. Class Imbalance — Strategy 2: Undersampling
# ─────────────────────────────────────────────
def apply_undersampling(X_train, y_train):
    print("\n[IMBALANCE] Strategy 2: Random Undersampling...")
    before = dict(pd.Series(y_train).value_counts().sort_index())
    rus    = RandomUnderSampler(random_state=RANDOM_STATE, sampling_strategy=0.3)
    X_res, y_res = rus.fit_resample(X_train, y_train)
    after  = dict(pd.Series(y_res).value_counts().sort_index())
    print(f"  Before : {before}")
    print(f"  After  : {after}")
    return X_res, y_res


# ─────────────────────────────────────────────
# 10. Full Preprocessing Pipeline
# ─────────────────────────────────────────────
def run_preprocessing(save=True):
    print("=" * 55)
    print("  TASK 2: DATA PREPROCESSING PIPELINE")
    print("  Dataset: IEEE CIS Fraud Detection (Real)")
    print("=" * 55)

    df = load_data()
    df = reduce_memory(df)
    df = drop_high_missing(df, threshold=0.9)
    df = handle_missing_values(df)
    df = feature_engineering(df)

    # Drop ID column
    df = df.drop(columns=["TransactionID"])

    # Split features and target
    y = df["isFraud"].astype(np.int8)
    X = df.drop(columns=["isFraud"])

    print(f"\n[SPLIT] Temporal split (no shuffle)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    print(f"  Train : {X_train.shape}  fraud={y_train.mean()*100:.2f}%")
    print(f"  Test  : {X_test.shape}  fraud={y_test.mean()*100:.2f}%")

    # Encode
    X_train, X_test, te = encode_categoricals(
        X_train.copy(), X_test.copy(), y_train
    )

    # Scale
    print("\n[SCALE] Standardising numeric features...")
    num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    scaler   = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols]  = scaler.transform(X_test[num_cols])

    # Feature selection
    X_train_sel, X_test_sel = select_features(X_train, X_test)

    # Imbalance strategies
    X_smote, y_smote = apply_smote(X_train_sel, y_train, sample_size=80000)
    X_under, y_under = apply_undersampling(X_train_sel, y_train)

    if save:
        print("\n[SAVE] Saving all artifacts...")
        X_train.to_parquet(os.path.join(DATA_DIR, "X_train.parquet"))
        X_test.to_parquet(os.path.join(DATA_DIR,  "X_test.parquet"))
        X_train_sel.to_parquet(os.path.join(DATA_DIR, "X_train_sel.parquet"))
        X_test_sel.to_parquet(os.path.join(DATA_DIR,  "X_test_sel.parquet"))
        pd.Series(y_train.values, name="isFraud").to_frame().to_parquet(
            os.path.join(DATA_DIR, "y_train.parquet"))
        pd.Series(y_test.values, name="isFraud").to_frame().to_parquet(
            os.path.join(DATA_DIR, "y_test.parquet"))
        pd.DataFrame(X_smote, columns=X_train_sel.columns).to_parquet(
            os.path.join(DATA_DIR, "X_smote.parquet"))
        pd.Series(y_smote, name="isFraud").to_frame().to_parquet(
            os.path.join(DATA_DIR, "y_smote.parquet"))
        pd.DataFrame(X_under, columns=X_train_sel.columns).to_parquet(
            os.path.join(DATA_DIR, "X_under.parquet"))
        pd.Series(y_under, name="isFraud").to_frame().to_parquet(
            os.path.join(DATA_DIR, "y_under.parquet"))
        joblib.dump(scaler, os.path.join(DATA_DIR, "scaler.pkl"))
        if te:
            joblib.dump(te, os.path.join(DATA_DIR, "target_encoder.pkl"))
        print("  All artifacts saved to data/")

    print("\n" + "=" * 55)
    print("  PREPROCESSING COMPLETE")
    print("=" * 55)
    print(f"  Full features    : {X_train.shape[1]}")
    print(f"  Selected features: {X_train_sel.shape[1]}")
    print(f"  Train (raw)      : {X_train.shape}")
    print(f"  Test             : {X_test.shape}")
    print(f"  SMOTE train      : {X_smote.shape}  fraud={pd.Series(y_smote).mean()*100:.1f}%")
    print(f"  Under train      : {X_under.shape}  fraud={pd.Series(y_under).mean()*100:.1f}%")
    print("  [DONE]")

    return (X_train_sel, X_test_sel, y_train, y_test,
            X_smote, y_smote, X_under, y_under, scaler)


if __name__ == "__main__":
    run_preprocessing(save=True)
