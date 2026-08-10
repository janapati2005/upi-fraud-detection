"""
generate_legit_traffic.py

Generates the 'background' legitimate UPI transaction traffic that our
fraud rings will later be injected into.

WHY THIS FILE EXISTS FIRST (before any fraud code):
Fraud detection only means something against a realistic noisy backdrop.
If we only generated fraud transactions, a model could trivially separate
"fraud" from "nothing" instead of learning to separate fraud from normal
human behavior. So we build the normal world first.

Design choices worth being able to explain in an interview:
1. Account age is log-normal, not uniform -> most accounts are old
   (established users), a smaller tail is new. New accounts alone must
   NOT be a clean fraud signal, because plenty of new accounts are
   legitimate. If it were a clean signal, the model would learn a
   shortcut instead of real structure.
2. ~90% of accounts get a unique device, ~10% share devices in small
   clusters (families/friends sharing a phone). This matters because if
   fraud device-rings are the ONLY shared-device clusters in the data,
   detecting them becomes trivial and proves nothing about the model.
3. Bank distribution is weighted (not uniform) to loosely match real
   mule-account concentration reported by India's Cyber Crime
   Coordination Centre - SBI, PNB, Canara, Kotak, and Airtel Payments
   Bank showed disproportionately high mule account counts in real
   enforcement data.
"""

import numpy as np
import pandas as pd
import uuid
from datetime import datetime, timedelta


# Weighted to loosely mirror real mule-account concentration by bank
# (SBI/PNB/Kotak skew higher, based on I4C enforcement data)
BANKS = ["SBI", "HDFC", "ICICI", "Axis", "Kotak", "PNB", "BOB", "Paytm_Payments_Bank"]
BANK_WEIGHTS = [0.22, 0.14, 0.13, 0.10, 0.13, 0.14, 0.08, 0.06]


def generate_accounts(n_accounts: int = 20000, seed: int = 42) -> pd.DataFrame:
    """
    Creates a population of accounts with:
      - account_id: unique identifier
      - account_age_days: log-normal distribution, most accounts 200-1500
        days old, small tail of very new accounts
      - device_id: ~90% unique devices, ~10% shared in clusters of 2-4
      - bank: weighted random assignment across 8 Indian banks/PSPs
    """
    rng = np.random.default_rng(seed)

    account_ids = [f"ACC{i:07d}" for i in range(n_accounts)]

    # Log-normal skew: most accounts are established (200-1500 days),
    # a smaller tail is brand new. Clipped to a sane [1, 3000] day range.
    account_age = rng.lognormal(mean=6.0, sigma=1.1, size=n_accounts).astype(int)
    account_age = np.clip(account_age, 1, 3000)

    # --- Device assignment ---
    # 90% of accounts get their own unique device.
    n_unique_device_accounts = int(n_accounts * 0.90)
    n_shared_pool_accounts = n_accounts - n_unique_device_accounts

    device_ids = np.empty(n_accounts, dtype=object)

    # Unique devices for the first 90% of accounts
    for i in range(n_unique_device_accounts):
        device_ids[i] = f"DEV{i:07d}"

    # Remaining 10% of accounts share devices in small clusters of 2-4
    # (simulates families/friends sharing a phone for UPI)
    remaining_indices = list(range(n_unique_device_accounts, n_accounts))
    rng.shuffle(remaining_indices)

    cluster_device_counter = n_unique_device_accounts
    idx_pointer = 0
    while idx_pointer < len(remaining_indices):
        cluster_size = rng.integers(2, 5)  # 2 to 4 accounts per shared device
        cluster_members = remaining_indices[idx_pointer: idx_pointer + cluster_size]
        shared_device_id = f"DEV{cluster_device_counter:07d}"
        for member_idx in cluster_members:
            device_ids[member_idx] = shared_device_id
        cluster_device_counter += 1
        idx_pointer += cluster_size

    bank_assignment = rng.choice(BANKS, size=n_accounts, replace=True, p=BANK_WEIGHTS)

    return pd.DataFrame({
        "account_id": account_ids,
        "account_age_days": account_age,
        "device_id": device_ids,
        "bank": bank_assignment,
    })


def generate_legit_transactions(accounts: pd.DataFrame, n_transactions: int = 200000,
                                  start_date: datetime = None, days_span: int = 90,
                                  seed: int = 42) -> pd.DataFrame:
    """
    Generates ordinary transaction traffic between the account population.

    Amount distributions differ by transaction type, mirroring real UPI
    usage:
      - P2P (55%): small-to-medium, casual (splitting bills, sending to family)
      - P2M (35%): merchant payments, clustering around common price points
      - bill_pay (10%): recurring, more uniform amounts
    """
    if start_date is None:
        start_date = datetime(2026, 1, 1)

    rng = np.random.default_rng(seed)
    n_accounts = len(accounts)

    txn_types = rng.choice(
        ["P2P", "P2M", "bill_pay"], size=n_transactions, p=[0.55, 0.35, 0.10]
    )

    amounts = np.zeros(n_transactions)
    p2p_mask = txn_types == "P2P"
    p2m_mask = txn_types == "P2M"
    bill_mask = txn_types == "bill_pay"

    amounts[p2p_mask] = rng.lognormal(mean=6.5, sigma=1.0, size=p2p_mask.sum())
    amounts[p2m_mask] = rng.lognormal(mean=5.8, sigma=0.7, size=p2m_mask.sum())
    amounts[bill_mask] = rng.lognormal(mean=6.9, sigma=0.5, size=bill_mask.sum())
    amounts = np.round(np.clip(amounts, 10, 200000), 2)

    sender_idx = rng.integers(0, n_accounts, size=n_transactions)
    receiver_idx = rng.integers(0, n_accounts, size=n_transactions)

    # avoid self-transfers (sender cannot equal receiver)
    same = sender_idx == receiver_idx
    while same.any():
        receiver_idx[same] = rng.integers(0, n_accounts, size=same.sum())
        same = sender_idx == receiver_idx

    timestamps = [
        start_date + timedelta(seconds=int(rng.uniform(0, days_span * 24 * 3600)))
        for _ in range(n_transactions)
    ]

    df = pd.DataFrame({
        "transaction_id": [str(uuid.uuid4()) for _ in range(n_transactions)],
        "timestamp": timestamps,
        "sender_id": accounts["account_id"].values[sender_idx],
        "receiver_id": accounts["account_id"].values[receiver_idx],
        "amount": amounts,
        "sender_device_id": accounts["device_id"].values[sender_idx],
        "sender_bank": accounts["bank"].values[sender_idx],
        "receiver_bank": accounts["bank"].values[receiver_idx],
        "transaction_type": txn_types,
        "sender_account_age_days": accounts["account_age_days"].values[sender_idx],
        "is_fraud": 0,
        "fraud_type": "none",
    })

    return df.sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    print("Generating account population...")
    accounts = generate_accounts(n_accounts=20000, seed=42)
    print(f"Accounts shape: {accounts.shape}")
    print(accounts.head())
    print("\nDevice sharing check (should show some devices with 2-4 accounts):")
    device_counts = accounts["device_id"].value_counts()
    print(device_counts[device_counts > 1].head())
    print(f"\nAccounts sharing a device: {(device_counts[accounts['device_id']].values > 1).sum()}")

    print("\nGenerating legit transactions...")
    txns = generate_legit_transactions(
        accounts, n_transactions=200000, start_date=datetime(2026, 1, 1), seed=42
    )
    print(f"\nTransactions shape: {txns.shape}")
    print(txns.head())
    print("\nTransaction type breakdown:")
    print(txns["transaction_type"].value_counts())
    print("\nAmount stats by type:")
    print(txns.groupby("transaction_type")["amount"].describe())

    # Save to processed data folder for the next step (fraud injection)
    accounts.to_csv("data/processed/accounts.csv", index=False)
    txns.to_csv("data/processed/legit_transactions.csv", index=False)
    print("\nSaved accounts.csv and legit_transactions.csv to data/processed/")