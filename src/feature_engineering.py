"""
feature_engineering.py

Builds numeric features for the baseline tabular model (XGBoost/
LightGBM). This is the LAST step before any graph is involved - the
baseline should represent what a "normal" fraud detection system does
WITHOUT graph structure, so that when we build the graph model in
Step 5-6, we can honestly measure how much the graph actually adds.

CRITICAL DESIGN RULE: every engineered feature must be CAUSAL - i.e.
computed using only transactions that happened BEFORE the current one,
for the same account. If we used the whole dataset (including future
transactions) to compute "how many receivers has this sender used",
that would be leakage - in the real world, a live fraud system only
ever knows the past at the moment it scores a transaction. All
functions below respect this by sorting by timestamp and using
pandas' expanding/shift operations, never a global groupby.

WHY THESE SPECIFIC FEATURES: they are not arbitrary - each one
directly encodes a signal we PROVED separates fraud from its
legitimate look-alike during Step 2's hard-negative audit:

  Feature                          Encodes the same signal proven in...
  ------------------------------------------------------------------
  distinct_receivers_last_10       smurfing vs legit_repeated_payment
  seconds_since_sender_last_txn    mule_chain vs legit_family_chain
  receiver_active_days_so_far      fan_in_funnel vs legit_recurring_merchant
  sender_prior_txn_count           sleeper_mule vs legit_dormant_reactivation
"""

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")

    # --- Sender-side causal (expanding) features ---
    df["sender_prior_txn_count"] = df.groupby("sender_id").cumcount()

    # distinct receivers this sender has used so far (expanding nunique,
    # causal because cumcount-style expanding respects row order after sort)
    def _expanding_nunique(s):
        seen = set()
        out = []
        for v in s:
            out.append(len(seen))
            seen.add(v)
        return out

    df["sender_distinct_receivers_so_far"] = (
        df.groupby("sender_id")["receiver_id"].transform(_expanding_nunique)
    )

    # time since this sender's previous transaction (seconds) - the core
    # signal that separates fast fraud chains/smurfing from slow legit behavior
    df["prev_txn_time"] = df.groupby("sender_id")["timestamp"].shift(1)
    df["seconds_since_sender_last_txn"] = (
        (df["timestamp"] - df["prev_txn_time"]).dt.total_seconds()
    )
    # first transaction for a sender has no "previous" - fill with a large
    # number (effectively "infinitely long since last txn")
    df["seconds_since_sender_last_txn"] = df["seconds_since_sender_last_txn"].fillna(999999)

    # rolling window: distinct receivers in the sender's last 10 transactions
    # (a bounded-recency version of the smurfing signal - real systems use
    # windows, not all-time counts, since old behavior matters less)
    def _rolling_distinct(group, window=10):
        receivers = group["receiver_id"].values
        out = np.zeros(len(receivers), dtype=int)
        for i in range(len(receivers)):
            start = max(0, i - window)
            out[i] = len(set(receivers[start:i])) if i > 0 else 0
        return out

    df["distinct_receivers_last_10"] = 0
    for _, group in df.groupby("sender_id"):
        df.loc[group.index, "distinct_receivers_last_10"] = _rolling_distinct(group)

    # --- Receiver-side causal features (fan-in / recurrence signal) ---
    df["receiver_prior_txn_count"] = df.groupby("receiver_id").cumcount()

    def _expanding_distinct_days(group):
        days_seen = set()
        out = []
        for ts in group["timestamp"]:
            out.append(len(days_seen))
            days_seen.add(ts.date())
        return out

    df["receiver_active_days_so_far"] = 0
    for _, group in df.groupby("receiver_id"):
        df.loc[group.index, "receiver_active_days_so_far"] = _expanding_distinct_days(group)

    # --- Amount-based features ---
    df["sender_amount_running_mean"] = (
        df.groupby("sender_id")["amount"].transform(lambda x: x.expanding().mean().shift(1))
    )
    df["sender_amount_running_mean"] = df["sender_amount_running_mean"].fillna(df["amount"])
    df["amount_vs_sender_avg_ratio"] = df["amount"] / (df["sender_amount_running_mean"] + 1)

    # --- Simple contextual features ---
    df["same_bank"] = (df["sender_bank"] == df["receiver_bank"]).astype(int)
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["is_business_hours"] = df["hour_of_day"].between(9, 21).astype(int)
    df["log_amount"] = np.log1p(df["amount"])
    df["log_account_age"] = np.log1p(df["sender_account_age_days"])

    feature_cols = [
        "log_amount", "log_account_age", "same_bank", "hour_of_day", "is_business_hours",
        "sender_prior_txn_count", "sender_distinct_receivers_so_far",
        "seconds_since_sender_last_txn", "distinct_receivers_last_10",
        "receiver_prior_txn_count", "receiver_active_days_so_far",
        "amount_vs_sender_avg_ratio",
    ]

    # one-hot transaction_type
    txn_type_dummies = pd.get_dummies(df["transaction_type"], prefix="txn_type")
    df = pd.concat([df, txn_type_dummies], axis=1)
    feature_cols += list(txn_type_dummies.columns)

    return df, feature_cols


if __name__ == "__main__":
    df = pd.read_csv("data/processed/final_synthetic_dataset.csv")
    df_feat, feature_cols = build_features(df)

    print("Feature engineering complete.")
    print("Total rows:", len(df_feat))
    print("Feature columns:", feature_cols)
    print("\nSample features for a fraud row (smurfing) vs a legit lookalike row:")
    smurf_sample = df_feat[df_feat.pattern == "smurfing"][feature_cols + ["pattern"]].head(2)
    repeat_sample = df_feat[df_feat.pattern == "legit_repeated_payment"][feature_cols + ["pattern"]].head(2)
    print(pd.concat([smurf_sample, repeat_sample]))

    # --- Verification: confirm the engineered features actually carry
    # the signal we designed them to carry ---
    smurf_receivers = df_feat[df_feat.pattern == "smurfing"]["distinct_receivers_last_10"].mean()
    repeat_receivers = df_feat[df_feat.pattern == "legit_repeated_payment"]["distinct_receivers_last_10"].mean()
    print(f"\nAvg distinct_receivers_last_10 - smurfing: {smurf_receivers:.2f} | legit repeated payment: {repeat_receivers:.2f}")
    assert smurf_receivers > repeat_receivers, "engineered feature should separate smurfing from its lookalike!"

    df_feat.to_csv("data/processed/features_dataset.csv", index=False)
    print("\nSaved features_dataset.csv to data/processed/")