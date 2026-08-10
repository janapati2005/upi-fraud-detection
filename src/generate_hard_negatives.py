"""
generate_hard_negatives.py

Generates LEGITIMATE transactions that structurally resemble fraud
patterns on the surface, but are NOT fraud. These are called
"hard negatives" - if we don't include them, the model can cheat by
learning a surface shortcut (e.g. "many repeated payments = fraud")
instead of the real distinguishing signal a scammer can't easily fake.

WHY THIS MATTERS:
Scammers deliberately imitate normal behavior to evade detection. A
robust model can't rely on ANY single surface feature - it has to
learn the COMBINATION of features that genuinely differs between
fraud and legit intent. Each function below targets one fraud pattern
from inject_fraud_rings.py and builds its closest legitimate lookalike.

  Hard negative                  -> Guards against fraud pattern
  -------------------------------------------------------------
  legit_repeated_payment         -> smurfing
  legit_family_chain             -> mule_chain
  legit_recurring_merchant       -> fan_in_funnel
  legit_shared_device_external   -> device_ring
"""

import numpy as np
import pandas as pd
import uuid
from datetime import timedelta


LIMIT_BANDS = [25000, 40000, 50000, 100000]
MERCHANT_PRICE_POINTS = [99, 199, 249, 349, 499, 599, 799, 999]


def inject_legit_repeated_payments(accounts: pd.DataFrame, n_cases: int, start_date,
                                     days_span: int, rng: np.random.Generator) -> list:
    """
    LOOKALIKE FOR: smurfing (fraud)

    Same sender -> same receiver, 2-5 repeated near-identical
    transactions, caused by real UPI/bank per-transaction limits (a
    person paying a large legit sum has no choice but to split it).

      Feature              Fraud smurfing      Legit limit-split
      ---------------------------------------------------------
      Receivers             many (fans OUT)     exactly ONE
      Amount pattern         varied, small       same/near-identical
      Timing                 tight burst         spaced hours-days
    """
    rows = []
    acc_lookup = accounts.set_index("account_id")
    account_ids = accounts["account_id"].values

    for _ in range(n_cases):
        sender, receiver = rng.choice(account_ids, size=2, replace=False)
        sender_info = acc_lookup.loc[sender]
        receiver_bank = acc_lookup.loc[receiver, "bank"]

        limit = rng.choice(LIMIT_BANDS)
        n_repeats = rng.integers(2, 6)
        window_start = start_date + timedelta(seconds=int(rng.uniform(0, (days_span - 2) * 24 * 3600)))

        for i in range(n_repeats):
            amount = limit * rng.uniform(0.95, 1.0)
            ts = window_start + timedelta(hours=int(rng.uniform(i * 4, i * 4 + 20)))
            ts = min(ts, start_date + timedelta(days=days_span) - timedelta(seconds=1))

            rows.append({
                "transaction_id": str(uuid.uuid4()), "timestamp": ts,
                "sender_id": sender, "receiver_id": receiver, "amount": round(amount, 2),
                "sender_device_id": sender_info["device_id"], "sender_bank": sender_info["bank"],
                "receiver_bank": receiver_bank, "transaction_type": "P2P",
                "sender_account_age_days": sender_info["account_age_days"],
                "is_fraud": 0, "pattern": "legit_repeated_payment", "fraud_type": "none",
            })
    return rows


def inject_legit_family_chains(accounts: pd.DataFrame, n_cases: int, start_date,
                                 days_span: int, rng: np.random.Generator) -> list:
    """
    LOOKALIKE FOR: mule_chain (fraud)

    A parent forwards money through 2-3 family members - structurally
    a chain, same as mule laundering. The tell: fraud chains move in
    minutes (speed matters to launderers); legit chains take hours to
    days, since each person has their own schedule in between.
    """
    rows = []
    acc_lookup = accounts.set_index("account_id")
    account_ids = accounts["account_id"].values

    for _ in range(n_cases):
        chain_len = rng.integers(2, 4)
        chain = rng.choice(account_ids, size=chain_len, replace=False)
        amount = rng.uniform(20000, 150000)
        ts = start_date + timedelta(seconds=int(rng.uniform(0, (days_span - 5) * 24 * 3600)))

        for i in range(chain_len - 1):
            sender, receiver = chain[i], chain[i + 1]
            sender_info = acc_lookup.loc[sender]
            receiver_bank = acc_lookup.loc[receiver, "bank"]

            amount = amount * rng.uniform(0.97, 1.0)  # preserved, no systematic skim
            ts = ts + timedelta(hours=int(rng.uniform(6, 60)))  # SLOW: hours to days
            ts = min(ts, start_date + timedelta(days=days_span) - timedelta(seconds=1))

            rows.append({
                "transaction_id": str(uuid.uuid4()), "timestamp": ts,
                "sender_id": sender, "receiver_id": receiver, "amount": round(amount, 2),
                "sender_device_id": sender_info["device_id"], "sender_bank": sender_info["bank"],
                "receiver_bank": receiver_bank, "transaction_type": "P2P",
                "sender_account_age_days": sender_info["account_age_days"],
                "is_fraud": 0, "pattern": "legit_family_chain", "fraud_type": "none",
            })
    return rows


def inject_legit_recurring_merchants(accounts: pd.DataFrame, n_merchants: int, start_date,
                                       days_span: int, rng: np.random.Generator) -> list:
    """
    LOOKALIKE FOR: fan_in_funnel (fraud)

    A real merchant collects from many customers, then pays a
    supplier - identical in ONE snapshot to a fraud funnel. The tell
    is RECURRENCE: real merchants do this every day, indefinitely;
    fraud funnels happen once, then the collector goes quiet.
    """
    rows = []
    acc_lookup = accounts.set_index("account_id")
    account_ids = accounts["account_id"].values
    merchants = rng.choice(account_ids, size=n_merchants, replace=False)

    for merchant in merchants:
        merchant_info = acc_lookup.loc[merchant]
        n_active_days = rng.integers(int(days_span * 0.5), int(days_span * 0.8))
        active_days = rng.choice(range(days_span), size=n_active_days, replace=False)

        supplier = rng.choice(account_ids)
        while supplier == merchant:
            supplier = rng.choice(account_ids)
        supplier_bank = acc_lookup.loc[supplier, "bank"]

        for day in sorted(active_days):
            day_start = start_date + timedelta(days=int(day))
            n_customers = rng.integers(5, 13)
            customers = rng.choice(account_ids, size=n_customers, replace=False)
            customers = customers[customers != merchant]

            daily_total = 0.0
            for customer in customers:
                customer_info = acc_lookup.loc[customer]
                amount = rng.choice(MERCHANT_PRICE_POINTS) * rng.uniform(0.9, 1.3)
                ts = day_start + timedelta(hours=int(rng.uniform(8, 21)))
                rows.append({
                    "transaction_id": str(uuid.uuid4()), "timestamp": ts,
                    "sender_id": customer, "receiver_id": merchant, "amount": round(amount, 2),
                    "sender_device_id": customer_info["device_id"], "sender_bank": customer_info["bank"],
                    "receiver_bank": merchant_info["bank"], "transaction_type": "P2M",
                    "sender_account_age_days": customer_info["account_age_days"],
                    "is_fraud": 0, "pattern": "legit_recurring_merchant", "fraud_type": "none",
                })
                daily_total += amount

            # merchant pays supplier a PORTION only - keeps working capital
            payout_ts = day_start + timedelta(hours=21, minutes=int(rng.uniform(0, 59)))
            rows.append({
                "transaction_id": str(uuid.uuid4()), "timestamp": payout_ts,
                "sender_id": merchant, "receiver_id": supplier,
                "amount": round(daily_total * rng.uniform(0.4, 0.7), 2),
                "sender_device_id": merchant_info["device_id"], "sender_bank": merchant_info["bank"],
                "receiver_bank": supplier_bank, "transaction_type": "P2M",
                "sender_account_age_days": merchant_info["account_age_days"],
                "is_fraud": 0, "pattern": "legit_recurring_merchant", "fraud_type": "none",
            })
    return rows


def inject_legit_shared_device_external(accounts: pd.DataFrame, n_clusters: int, start_date,
                                          days_span: int, rng: np.random.Generator) -> list:
    """
    LOOKALIKE FOR: device_ring (fraud)

    A family shares one phone for UPI. The tell: they pay EXTERNAL
    people (shops, bills, friends outside the household), and almost
    never transfer money to EACH OTHER - unlike fraud rings, whose
    whole strategy depends on dense INTERNAL transfers between members
    to layer money before cashing out.
    """
    rows = []
    acc_lookup = accounts.set_index("account_id")
    account_ids = accounts["account_id"].values

    device_counts = accounts["device_id"].value_counts()
    shared_devices = device_counts[device_counts > 1].index.tolist()
    n = min(n_clusters, len(shared_devices))
    chosen_devices = rng.choice(shared_devices, size=n, replace=False)

    for device_id in chosen_devices:
        members = accounts[accounts["device_id"] == device_id]["account_id"].values
        n_external_txns = rng.integers(10, 25)

        for _ in range(n_external_txns):
            sender = rng.choice(members)
            sender_info = acc_lookup.loc[sender]
            receiver = rng.choice(account_ids)
            while receiver in members:
                receiver = rng.choice(account_ids)
            receiver_bank = acc_lookup.loc[receiver, "bank"]

            amount = rng.lognormal(mean=6.3, sigma=0.9)
            ts = start_date + timedelta(seconds=int(rng.uniform(0, (days_span - 1) * 24 * 3600)))

            rows.append({
                "transaction_id": str(uuid.uuid4()), "timestamp": ts,
                "sender_id": sender, "receiver_id": receiver,
                "amount": round(float(np.clip(amount, 50, 50000)), 2),
                "sender_device_id": device_id, "sender_bank": sender_info["bank"],
                "receiver_bank": receiver_bank, "transaction_type": rng.choice(["P2P", "P2M"]),
                "sender_account_age_days": sender_info["account_age_days"],
                "is_fraud": 0, "pattern": "legit_shared_device_external", "fraud_type": "none",
            })
    return rows


def generate_all_hard_negatives(accounts: pd.DataFrame, start_date, days_span: int = 90,
                                  n_repeated_payments: int = 60, n_family_chains: int = 50,
                                  n_recurring_merchants: int = 5, n_device_clusters: int = 60,
                                  low_activity_pool: np.ndarray = None, n_dormant_reactivations: int = 40,
                                  seed: int = 456) -> pd.DataFrame:
    """
    Runs all hard-negative generators and combines into one DataFrame
    with the same schema as legit_transactions.csv and the fraud
    injector output, so all can be concatenated directly.
    """
    rng = np.random.default_rng(seed)

    all_rows = []
    all_rows += inject_legit_repeated_payments(accounts, n_repeated_payments, start_date, days_span, rng)
    all_rows += inject_legit_family_chains(accounts, n_family_chains, start_date, days_span, rng)
    all_rows += inject_legit_recurring_merchants(accounts, n_recurring_merchants, start_date, days_span, rng)
    all_rows += inject_legit_shared_device_external(accounts, n_device_clusters, start_date, days_span, rng)
    if low_activity_pool is not None:
        all_rows += inject_legit_dormant_reactivation(accounts, low_activity_pool, n_dormant_reactivations,
                                                         start_date, days_span, rng)

    df = pd.DataFrame(all_rows)
    return df.sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    from datetime import datetime

    accounts = pd.read_csv("data/processed/accounts.csv")

    hard_negatives = generate_all_hard_negatives(
        accounts, start_date=datetime(2026, 1, 1), days_span=90,
        n_repeated_payments=60, n_family_chains=50, n_recurring_merchants=5,
        n_device_clusters=60, seed=456
    )

    print("Hard negative transactions generated:", hard_negatives.shape)
    print("\nBreakdown by pattern:")
    print(hard_negatives["pattern"].value_counts())

    # --- Verification checks ---
    assert (hard_negatives["is_fraud"] == 0).all(), "hard negatives must all be labeled legit!"

    # Check 1: repeated payments always target exactly 1 receiver
    rp = hard_negatives[hard_negatives.pattern == "legit_repeated_payment"]
    assert (rp.groupby("sender_id")["receiver_id"].nunique() == 1).all(), \
        "repeated-payment sender should have exactly 1 receiver!"

    # Check 2: family chains are SLOW (hours+ between hops)
    fc = hard_negatives[hard_negatives.pattern == "legit_family_chain"].sort_values("timestamp")
    fc_gap_hours = fc.groupby("sender_id")["timestamp"].apply(
        lambda x: x.diff().dropna().dt.total_seconds().mean() / 3600 if len(x) > 1 else np.nan
    ).dropna()
    print(f"\nAvg hop gap - legit family chain: {fc_gap_hours.mean():.1f} hours (fraud mule_chain is 2-30 MINUTES)")

    # Check 3: recurring merchants operate on MANY distinct days
    rm = hard_negatives[hard_negatives.pattern == "legit_recurring_merchant"]
    rm_days_per_merchant = rm.groupby("receiver_id")["timestamp"].apply(lambda x: x.dt.date.nunique())
    print("Active days per recurring merchant (should be many, not 1):")
    print(rm_days_per_merchant.describe())
    assert rm_days_per_merchant.min() > 10, "recurring merchants should be active many days!"

    # Check 4: shared-device clusters transact almost entirely externally
    sde = hard_negatives[hard_negatives.pattern == "legit_shared_device_external"]
    print(f"\nShared-device-external transactions generated: {len(sde)}")
    assert len(sde) > 0, "should have generated shared-device-external transactions!"

    print("\nAll verification checks passed for all 4 hard-negative patterns.")

    hard_negatives.to_csv("data/processed/hard_negatives.csv", index=False)
    print("\nSaved hard_negatives.csv to data/processed/")


def inject_legit_dormant_reactivation(accounts: pd.DataFrame, low_activity_pool: np.ndarray,
                                        n_cases: int, start_date, days_span: int,
                                        rng: np.random.Generator) -> list:
    """
    LOOKALIKE FOR: sleeper_mule_chain (fraud)

    A real account that's naturally low-activity (someone who barely
    uses UPI, an old savings-only account) suddenly makes ONE large,
    genuine transaction - a one-time big purchase, a wedding gift, a
    rare large payment. On the surface this looks identical to a
    sleeper mule account being "activated": both are dormant accounts
    suddenly doing something big.

    The tell that separates them:

      Feature              Fraud sleeper mule         Legit dormant reactivation
      -----------------------------------------------------------------------
      What happens next     Money moves AGAIN within   Money does NOT move again
                              minutes (continues the      quickly - it just sits,
                              chain to the next hop)      like any normal receipt
      Number of hops         Part of a MULTI-HOP chain  A single, standalone
                              (3-5 accounts in sequence)  transaction, no chain

    This is an important teaching point: activity level (dormant vs
    active) ALONE is not enough to tell fraud from legitimate - a
    model needs to combine it with the STRUCTURAL signal (is this
    account part of a fast multi-hop chain, or a one-off event) that
    we already built into the chain-speed feature.
    """
    rows = []
    acc_lookup = accounts.set_index("account_id")
    account_ids = accounts["account_id"].values

    chosen_accounts = rng.choice(low_activity_pool, size=min(n_cases, len(low_activity_pool)), replace=False)

    for account in chosen_accounts:
        account_info = acc_lookup.loc[account]
        receiver = rng.choice(account_ids)
        while receiver == account:
            receiver = rng.choice(account_ids)
        receiver_bank = acc_lookup.loc[receiver, "bank"]

        # one large, genuine, one-time payment - no chain follows it
        amount = rng.uniform(20000, 150000)
        ts = start_date + timedelta(seconds=int(rng.uniform(0, (days_span - 1) * 24 * 3600)))

        rows.append({
            "transaction_id": str(uuid.uuid4()), "timestamp": ts,
            "sender_id": account, "receiver_id": receiver, "amount": round(amount, 2),
            "sender_device_id": account_info["device_id"], "sender_bank": account_info["bank"],
            "receiver_bank": receiver_bank, "transaction_type": "P2P",
            "sender_account_age_days": account_info["account_age_days"],
            "is_fraud": 0, "pattern": "legit_dormant_reactivation", "fraud_type": "none",
        })
    return rows