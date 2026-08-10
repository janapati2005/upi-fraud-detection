"""
train_baseline_model.py

Trains the baseline tabular models (XGBoost and LightGBM) to predict
one of 5 classes: legit ("none") or one of the 4 fraud typologies
(refund_fraud_ring, mule_account_network, fake_qr_funnel,
account_takeover). This is a MULTI-CLASS model from the start, per
project decision - no binary-first compromise.

WHY THIS MODEL MATTERS EVEN THOUGH IT'S NOT THE FINAL MODEL:
This baseline uses NO graph structure - only per-transaction and
simple account-history features (Step 4's feature_engineering.py).
Its whole purpose is to be BEATEN by the graph model in Step 6. If
the baseline already caught everything, that would mean the graph
model adds nothing - so this number is the yardstick your entire
"why graph ML" argument stands on.

KEY DESIGN DECISIONS EXPLAINED:

1. TIME-BASED SPLIT, NOT RANDOM SPLIT:
   We split by timestamp (train on the first ~70 days, test on the
   last ~20 days) instead of a random row split. A random split would
   let the model "see the future" - e.g. train on some transactions
   from a fraud ring and test on OTHER transactions from that SAME
   ring, which leaks ring-specific patterns and makes the model look
   better than it really is. A time split mimics how the model would
   actually be deployed: trained on past data, tested on data it
   couldn't have seen yet.

2. CLASS IMBALANCE HANDLING - class_weight, not SMOTE, here:
   With 5 classes and some typologies having only ~150-660 examples,
   applying SMOTE (oversampling by interpolating between minority
   examples) on top of already-synthetic data risks creating even
   less realistic synthetic-of-synthetic points, especially for the
   smallest classes. Instead we use CLASS WEIGHTS - the model is
   penalized more heavily for getting rare classes wrong during
   training, without fabricating any new rows. This is a more
   conservative, defensible choice for a dataset that's already
   partly synthetic.

3. MACRO-AVERAGED METRICS, NOT ACCURACY:
   With ~98% of transactions being legit, a model that predicts
   "legit" for everything would score ~98% accuracy while catching
   ZERO fraud - accuracy is meaningless here. We use per-class
   Precision/Recall/F1 and macro-averaged F1 (treats every class,
   including the smallest, as equally important) plus AUC-PR.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_recall_fscore_support, roc_auc_score
)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb


def time_based_split(df: pd.DataFrame, train_frac: float = 0.7):
    """
    Splits by timestamp, not randomly - train on the earliest
    train_frac of the time window, test on everything after.
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df) * train_frac)
    split_time = df.iloc[split_idx]["timestamp"]

    train_df = df[df["timestamp"] < split_time].copy()
    test_df = df[df["timestamp"] >= split_time].copy()
    return train_df, test_df, split_time


def evaluate_model(y_true, y_pred, y_proba, label_encoder, model_name: str):
    print(f"\n{'='*60}\n{model_name} - Evaluation\n{'='*60}")

    class_names = label_encoder.classes_
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Macro-averaged F1 (treats every class equally, including smallest): {macro_f1:.4f}")

    print("\nConfusion matrix (rows=true, cols=predicted):")
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    print(cm_df)

    # One-vs-rest AUC-PR per class (skip classes absent from test set)
    print("\nPer-class AUC-ROC (one-vs-rest):")
    for i, cls in enumerate(class_names):
        y_true_binary = (y_true == i).astype(int)
        if y_true_binary.sum() > 0 and y_true_binary.sum() < len(y_true_binary):
            auc = roc_auc_score(y_true_binary, y_proba[:, i])
            print(f"  {cls}: {auc:.4f}")
        else:
            print(f"  {cls}: N/A (not present in test set)")

    return macro_f1


if __name__ == "__main__":
    df = pd.read_csv("data/processed/features_dataset.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")

    feature_cols = [
        "log_amount", "log_account_age", "same_bank", "hour_of_day", "is_business_hours",
        "sender_prior_txn_count", "sender_distinct_receivers_so_far",
        "seconds_since_sender_last_txn", "distinct_receivers_last_10",
        "receiver_prior_txn_count", "receiver_active_days_so_far",
        "amount_vs_sender_avg_ratio",
        "txn_type_P2M", "txn_type_P2P", "txn_type_TRANSFER", "txn_type_bill_pay",
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    train_df, test_df, split_time = time_based_split(df, train_frac=0.7)
    print(f"Time-based split at: {split_time}")
    print(f"Train set: {len(train_df)} rows ({train_df['timestamp'].min()} to {train_df['timestamp'].max()})")
    print(f"Test set:  {len(test_df)} rows ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})")

    print("\nTrain set class distribution:")
    print(train_df["fraud_type"].value_counts())
    print("\nTest set class distribution:")
    print(test_df["fraud_type"].value_counts())

    # Encode the 5-class target: none + 4 typologies
    le = LabelEncoder()
    all_classes = sorted(df["fraud_type"].unique())
    le.fit(all_classes)

    X_train = train_df[feature_cols].fillna(0)
    y_train = le.transform(train_df["fraud_type"])
    X_test = test_df[feature_cols].fillna(0)
    y_test = le.transform(test_df["fraud_type"])

    # Class weights - NOT SMOTE (see module docstring for reasoning)
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    # --- XGBoost ---
    xgb_model = xgb.XGBClassifier(
        objective="multi:softprob", num_class=len(le.classes_),
        n_estimators=300, max_depth=6, learning_rate=0.1,
        eval_metric="mlogloss", random_state=42, n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train, sample_weight=sample_weights)
    xgb_pred = xgb_model.predict(X_test)
    xgb_proba = xgb_model.predict_proba(X_test)
    xgb_macro_f1 = evaluate_model(y_test, xgb_pred, xgb_proba, le, "XGBoost")

    # --- LightGBM ---
    lgb_model = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(le.classes_),
        n_estimators=300, max_depth=6, learning_rate=0.1,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_model.fit(X_train, y_train, sample_weight=sample_weights)
    lgb_pred = lgb_model.predict(X_test)
    lgb_proba = lgb_model.predict_proba(X_test)
    lgb_macro_f1 = evaluate_model(y_test, lgb_pred, lgb_proba, le, "LightGBM")

    print(f"\n{'='*60}\nBASELINE SUMMARY (this is the number Step 6's graph model must beat)\n{'='*60}")
    print(f"XGBoost macro-F1:  {xgb_macro_f1:.4f}")
    print(f"LightGBM macro-F1: {lgb_macro_f1:.4f}")

    # Feature importance - which engineered signals mattered most
    print("\nTop 10 feature importances (XGBoost):")
    importances = pd.Series(xgb_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print(importances.head(10))

    import joblib
    joblib.dump(xgb_model, "models/baseline_xgboost.pkl")
    joblib.dump(lgb_model, "models/baseline_lightgbm.pkl")
    joblib.dump(le, "models/label_encoder.pkl")
    print("\nSaved models to models/")