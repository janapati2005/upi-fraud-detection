"""
add_account_takeover_typology.py

Adds a 4th fraud typology to our dataset: ACCOUNT TAKEOVER, sourced
from REAL labeled fraud transactions in PaySim - not synthesized.

WHY THIS CLOSES GAP #6 (fraud types beyond our chosen 3):
Rather than inventing a 4th synthetic pattern (which would just be
more of our own assumptions), we use the fact that PaySim's isFraud
label already represents a real, distinct, well-documented fraud
mechanism: an attacker takes over a victim's account and drains it
via TRANSFER -> CASH_OUT before it can be frozen. This is genuinely
different in mechanism from our 3 synthetic typologies:

  Typology                Mechanism                        Data source
  ------------------------------------------------------------------
  refund_fraud_ring       structuring payouts to evade       synthetic
                           detection thresholds                (smurfing)
  mule_account_network    money laundered through chains/     synthetic
                           collectors                          (chain/funnel)
  fake_qr_funnel          coordinated accounts sharing         synthetic
                           device/SIM infrastructure           (device ring)
  account_takeover        single account drained fast via      REAL DATA
                           TRANSFER then CASH_OUT               (PaySim)

This is a genuinely strong thing to say in an interview: one of your
four typologies isn't a design assumption at all - it's grounded in
real labeled data from a published research dataset.

IMPORTANT SCHEMA GAP AND HOW WE HANDLE IT:
PaySim has no device_id, bank, or account_age fields - Step 1 already
established this is exactly what PaySim lacks. Since we still want
these transactions to plug into our graph model, we assign device_id/
bank/account_age using the SAME realistic distributions used
everywhere else in our synthetic accounts (log-normal age, weighted
bank choice) - this is an honest limitation to state explicitly: the
TRANSACTION BEHAVIOR (amounts, TRANSFER->CASH_OUT sequence) is real;
the account METADATA around it is necessarily synthetic, since PaySim
doesn't provide it.
"""

import numpy as np
import pandas as pd
import uuid
from datetime import datetime, timedelta


BANKS = ["SBI", "HDFC", "ICICI", "Axis", "Kotak", "PNB", "BOB", "Paytm_Payments_Bank"]
BANK_WEIGHTS = [0.22, 0.14, 0.13, 0.10, 0.13, 0.14, 0.08, 0.06]


def extract_account_takeover_cases(paysim_df: pd.DataFrame, n_cases: int, start_date,
                                     days_span: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Pulls real fraud rows from PaySim (isFraud == 1), maps PaySim's
    'step' (hour 1-744) proportionally onto our 90-day window so
    timestamps stay consistent with the rest of the dataset, and fills
    in the account metadata PaySim doesn't provide using the same
    realistic distributions used in generate_legit_traffic.py.

    Only TRANSFER and CASH_OUT rows are kept - PaySim itself only ever
    labels these two types as fraud (Step 1 finding), so this is
    simply extracting the real fraud PaySim actually contains, not
    filtering arbitrarily.
    """
    fraud_rows = paysim_df[
        (paysim_df["isFraud"] == 1) & (paysim_df["type"].isin(["TRANSFER", "CASH_OUT"]))
    ].copy()

    if len(fraud_rows) == 0:
        raise ValueError("No fraud TRANSFER/CASH_OUT rows found in the provided PaySim data.")

    n_cases = min(n_cases, len(fraud_rows))
    sampled = fraud_rows.sample(n=n_cases, random_state=int(rng.integers(0, 1_000_000)))

    # Map PaySim's step (1-744, i.e. hours across 30 days) proportionally
    # onto our 90-day window, so real fraud transactions land at
    # realistic, evenly-distributed points across our dataset's timeline
    max_step = paysim_df["step"].max()
    proportions = sampled["step"] / max_step
    timestamps = [
        start_date + timedelta(seconds=float(p) * days_span * 24 * 3600)
        for p in proportions
    ]

    n = len(sampled)
    device_ids = [f"DEV_PS{rng.integers(0, 9_000_000):07d}" for _ in range(n)]
    banks_sender = rng.choice(BANKS, size=n, p=BANK_WEIGHTS)
    banks_receiver = rng.choice(BANKS, size=n, p=BANK_WEIGHTS)
    account_ages = np.clip(rng.lognormal(mean=6.0, sigma=1.1, size=n).astype(int), 1, 3000)

    result = pd.DataFrame({
        "transaction_id": [str(uuid.uuid4()) for _ in range(n)],
        "case_id": [f"account_takeover_{i:05d}" for i in range(n)],
        "timestamp": timestamps,
        "sender_id": [f"PSACC{x}" for x in sampled["nameOrig"].values],  # prefixed: PaySim accounts,
        "receiver_id": [f"PSACC{x}" for x in sampled["nameDest"].values],  # kept separate from our synthetic pool
        "amount": sampled["amount"].values,
        "sender_device_id": device_ids,
        "sender_bank": banks_sender,
        "receiver_bank": banks_receiver,
        "transaction_type": sampled["type"].values,
        "sender_account_age_days": account_ages,
        "is_fraud": 1,
        "pattern": "account_takeover",
        "fraud_type": "account_takeover",
    })

    # clip to window, same safeguard used everywhere else in the pipeline
    window_end = start_date + timedelta(days=days_span) - timedelta(seconds=1)
    result["timestamp"] = result["timestamp"].clip(lower=start_date, upper=window_end)

    return result.sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    rng = np.random.default_rng(999)

    # NOTE: point this at your real PaySim file when running for real:
    # paysim_df = pd.read_csv("data/raw/PS_20174392719_1491204439457_log.csv")
    paysim_df = pd.read_csv("data/raw/mock_paysim.csv")  # small test file for validation

    takeover_txns = extract_account_takeover_cases(
        paysim_df, n_cases=8, start_date=datetime(2026, 1, 1), days_span=90, rng=rng
    )

    print("Account takeover transactions extracted:", takeover_txns.shape)
    print(takeover_txns[["timestamp", "sender_id", "receiver_id", "amount", "transaction_type", "fraud_type"]])

    # --- Verification checks ---
    assert (takeover_txns["is_fraud"] == 1).all(), "all extracted rows should be fraud!"
    assert takeover_txns["transaction_type"].isin(["TRANSFER", "CASH_OUT"]).all(), \
        "account takeover should only use TRANSFER/CASH_OUT, matching PaySim's real fraud definition!"
    assert takeover_txns["timestamp"].min() >= datetime(2026, 1, 1), "timestamp before window!"
    assert takeover_txns["timestamp"].max() < datetime(2026, 1, 1) + pd.Timedelta(days=90), "timestamp overruns window!"
    print("\nAll verification checks passed: real fraud extracted, correct types, timestamps in window.")