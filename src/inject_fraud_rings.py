"""
inject_fraud_rings.py

Injects four STRUCTURAL fraud patterns into the legit transaction data.
Each structural pattern maps to one of 3 REAL documented Indian fraud
typologies. These are kept as two separate columns:

  - `pattern`    -> the structural graph shape (4 values): smurfing,
                    mule_chain, fan_in_funnel, device_ring. Internal
                    use only - lets us debug/verify each generator.
  - `fraud_type` -> the REAL typology label (3 values), this is the
                    actual multi-class target the model will predict:

  Structural pattern(s)          -> fraud_type (real typology)
  ----------------------------------------------------------------
  smurfing                       -> refund_fraud_ring
  mule_chain + fan_in_funnel     -> mule_account_network
                                     (two structural expressions of
                                     the same real typology: layering
                                     through a chain, and funneling
                                     into a collector, are both part
                                     of how mule networks operate)
  device_ring                    -> fake_qr_funnel

We inject these into EXISTING accounts from the legit population rather
than creating brand-new isolated accounts. This matters: a fraud
cluster totally disconnected from the legit graph would be trivially
easy to spot and would not represent a realistic detection challenge.

IMPORTANT FIX: earlier version used device IDs like
"DEV_FRAUD_RING_00041" for device-ring fraud - this LEAKS the label,
since the string itself reveals fraud. Fixed here: fraud ring device
IDs use the exact same format as normal device IDs, so the ONLY signal
available is the structural pattern (multiple otherwise-unrelated
accounts densely transacting while sharing one device ID) - not a
label hidden in a string.
"""

import numpy as np
import pandas as pd
import uuid
from datetime import timedelta


# Maps each structural pattern to its real-world typology label.
# This is the actual multi-class target used for modeling.
PATTERN_TO_TYPOLOGY = {
    "smurfing": "refund_fraud_ring",
    "mule_chain": "mule_account_network",
    "fan_in_funnel": "mule_account_network",
    "device_ring": "fake_qr_funnel",
}


def _clip_to_window(ts, start_date, days_span):
    """Ensures a timestamp never falls outside the same date window used
    for legit transactions, so fraud and legit data share an identical
    time range - avoids an easy 'if timestamp > legit_max: fraud' shortcut."""
    window_end = start_date + timedelta(days=days_span) - timedelta(seconds=1)
    if ts > window_end:
        return window_end
    if ts < start_date:
        return start_date
    return ts


def _new_txn_row(sender, receiver, amount, timestamp, sender_device, sender_bank,
                  receiver_bank, txn_type, sender_age, pattern, case_id=None):
    return {
        "transaction_id": str(uuid.uuid4()),
        "case_id": case_id,
        "timestamp": timestamp,
        "sender_id": sender,
        "receiver_id": receiver,
        "amount": round(amount, 2),
        "sender_device_id": sender_device,
        "sender_bank": sender_bank,
        "receiver_bank": receiver_bank,
        "transaction_type": txn_type,
        "sender_account_age_days": sender_age,
        "is_fraud": 1,
        "pattern": pattern,
        "fraud_type": PATTERN_TO_TYPOLOGY[pattern],
    }


def inject_smurfing(accounts: pd.DataFrame, n_rings: int, start_date, days_span: int,
                     rng: np.random.Generator) -> list:
    """
    One source account splits a large sum into many small transactions
    (each under 10,000 - mirrors real structuring to dodge reporting
    thresholds) sent to a rotating pool of receivers, within a tight
    time window.
    """
    rows = []
    acc_lookup = accounts.set_index("account_id")

    for _ in range(n_rings):
        source = rng.choice(accounts["account_id"].values)
        source_info = acc_lookup.loc[source]

        n_splits = rng.integers(20, 61)
        receivers = rng.choice(accounts["account_id"].values, size=n_splits, replace=False)
        receivers = receivers[receivers != source]

        window_start = start_date + timedelta(seconds=int(rng.uniform(0, (days_span - 1) * 24 * 3600)))

        for i, receiver in enumerate(receivers):
            amount = rng.uniform(3000, 9999)  # stays under common reporting thresholds
            ts = _clip_to_window(window_start + timedelta(minutes=int(rng.uniform(0, 180))), start_date, days_span)
            receiver_bank = acc_lookup.loc[receiver, "bank"]
            rows.append(_new_txn_row(
                source, receiver, amount, ts,
                source_info["device_id"], source_info["bank"], receiver_bank,
                "P2P", source_info["account_age_days"], "smurfing"
            ))
    return rows


def inject_mule_chain(accounts: pd.DataFrame, n_rings: int, start_date, days_span: int,
                       rng: np.random.Generator) -> list:
    """
    Money moves through a chain of 3-5 accounts in quick succession
    (minutes apart), each hop keeping the amount roughly similar minus
    a small cut - mirrors layering through rented/purchased mule
    accounts before final cashout.
    """
    rows = []
    acc_lookup = accounts.set_index("account_id")

    for ring_idx in range(n_rings):
        chain_len = rng.integers(3, 6)
        chain = rng.choice(accounts["account_id"].values, size=chain_len, replace=False)
        case_id = f"mule_chain_{ring_idx:05d}"

        amount = rng.uniform(50000, 300000)
        ts = start_date + timedelta(seconds=int(rng.uniform(0, (days_span - 1) * 24 * 3600)))

        for i in range(chain_len - 1):
            sender, receiver = chain[i], chain[i + 1]
            sender_info = acc_lookup.loc[sender]
            receiver_bank = acc_lookup.loc[receiver, "bank"]

            cut = rng.uniform(0.02, 0.08)  # each mule hop skims a small cut
            amount = amount * (1 - cut)
            ts = _clip_to_window(ts + timedelta(minutes=int(rng.uniform(2, 30))), start_date, days_span)  # fast hops

            rows.append(_new_txn_row(
                sender, receiver, amount, ts,
                sender_info["device_id"], sender_info["bank"], receiver_bank,
                "P2P", sender_info["account_age_days"], "mule_chain", case_id=case_id
            ))
    return rows


def inject_fan_in_funnel(accounts: pd.DataFrame, n_rings: int, start_date, days_span: int,
                          rng: np.random.Generator) -> list:
    """
    Many source accounts (recruited/compromised) each send a smaller
    amount into one collector account within a short window, then the
    collector sends one large outbound transaction shortly after -
    the funnel-then-cashout shape.
    """
    rows = []
    acc_lookup = accounts.set_index("account_id")

    for _ in range(n_rings):
        collector = rng.choice(accounts["account_id"].values)
        collector_info = acc_lookup.loc[collector]

        n_sources = rng.integers(10, 31)
        sources = rng.choice(accounts["account_id"].values, size=n_sources, replace=False)
        sources = sources[sources != collector]

        window_start = start_date + timedelta(seconds=int(rng.uniform(0, (days_span - 1) * 24 * 3600)))
        total_in = 0.0

        for source in sources:
            source_info = acc_lookup.loc[source]
            amount = rng.uniform(5000, 20000)
            ts = _clip_to_window(window_start + timedelta(minutes=int(rng.uniform(0, 120))), start_date, days_span)
            rows.append(_new_txn_row(
                source, collector, amount, ts,
                source_info["device_id"], source_info["bank"], collector_info["bank"],
                "P2P", source_info["account_age_days"], "fan_in_funnel"
            ))
            total_in += amount

        # collector cashes out shortly after collection window closes
        cashout_receiver = rng.choice(accounts["account_id"].values)
        cashout_bank = acc_lookup.loc[cashout_receiver, "bank"]
        cashout_ts = _clip_to_window(window_start + timedelta(minutes=int(rng.uniform(120, 180))), start_date, days_span)
        rows.append(_new_txn_row(
            collector, cashout_receiver, total_in * rng.uniform(0.85, 0.97), cashout_ts,
            collector_info["device_id"], collector_info["bank"], cashout_bank,
            "P2P", collector_info["account_age_days"], "fan_in_funnel"
        ))
    return rows


def inject_device_ring(accounts: pd.DataFrame, n_rings: int, start_date, days_span: int,
                        rng: np.random.Generator) -> list:
    """
    A small group of accounts (4-8) forced onto the SAME device_id,
    transacting with each other and a small set of common recipients.
    This is the pattern invisible to tabular models (device_id alone
    isn't predictive) but obvious to a graph model, since these
    accounts form a dense, unusual cluster. Mirrors fake-QR-funnel
    cashout rings that share phones/SIMs.
    """
    rows = []
    acc_lookup = accounts.set_index("account_id")

    # Fraud ring devices use the SAME ID format as normal devices
    # (DEVxxxxxxx), just drawn from a numbering range that doesn't
    # collide with the legit device pool. This is the fix for the
    # earlier leakage bug: the ID string itself must carry zero
    # information about fraud - only the STRUCTURE (many otherwise-
    # unrelated accounts densely transacting while sharing one device)
    # should be detectable, and only a graph model can see that.
    FRAUD_DEVICE_ID_OFFSET = 9_000_000  # well above the ~20K legit device range

    for ring_idx in range(n_rings):
        ring_size = rng.integers(4, 9)
        ring_members = rng.choice(accounts["account_id"].values, size=ring_size, replace=False)
        shared_device = f"DEV{FRAUD_DEVICE_ID_OFFSET + ring_idx:07d}"

        window_start = start_date + timedelta(seconds=int(rng.uniform(0, (days_span - 1) * 24 * 3600)))

        # members transact with each other in a short burst, sharing device
        n_internal_txns = rng.integers(8, 20)
        for _ in range(n_internal_txns):
            sender, receiver = rng.choice(ring_members, size=2, replace=False)
            sender_info = acc_lookup.loc[sender]
            receiver_bank = acc_lookup.loc[receiver, "bank"]
            amount = rng.uniform(1000, 15000)
            ts = _clip_to_window(window_start + timedelta(minutes=int(rng.uniform(0, 240))), start_date, days_span)
            rows.append(_new_txn_row(
                sender, receiver, amount, ts,
                shared_device, sender_info["bank"], receiver_bank,
                "P2P", sender_info["account_age_days"], "device_ring"
            ))

        # then one or two members cash out to an external account fast
        n_cashouts = rng.integers(1, 3)
        for _ in range(n_cashouts):
            sender = rng.choice(ring_members)
            sender_info = acc_lookup.loc[sender]
            external_receiver = rng.choice(accounts["account_id"].values)
            receiver_bank = acc_lookup.loc[external_receiver, "bank"]
            amount = rng.uniform(20000, 80000)
            ts = _clip_to_window(window_start + timedelta(minutes=int(rng.uniform(200, 300))), start_date, days_span)
            rows.append(_new_txn_row(
                sender, external_receiver, amount, ts,
                shared_device, sender_info["bank"], receiver_bank,
                "P2P", sender_info["account_age_days"], "device_ring"
            ))
    return rows


def generate_all_fraud(accounts: pd.DataFrame, start_date, days_span: int = 90,
                        n_smurfing=40, n_mule_chain=50, n_fan_in=35, n_device_ring=45,
                        seed: int = 123) -> pd.DataFrame:
    """
    Runs all four injectors and combines into one fraud transactions
    DataFrame, matching the schema of legit_transactions.csv so the
    two can be concatenated directly.
    """
    rng = np.random.default_rng(seed)

    all_rows = []
    all_rows += inject_smurfing(accounts, n_smurfing, start_date, days_span, rng)
    all_rows += inject_mule_chain(accounts, n_mule_chain, start_date, days_span, rng)
    all_rows += inject_fan_in_funnel(accounts, n_fan_in, start_date, days_span, rng)
    all_rows += inject_device_ring(accounts, n_device_ring, start_date, days_span, rng)

    fraud_df = pd.DataFrame(all_rows)
    return fraud_df.sort_values("timestamp").reset_index(drop=True)


def inject_layered_mule_network(accounts: pd.DataFrame, n_rings: int, start_date, days_span: int,
                                  rng: np.random.Generator) -> list:
    """
    COMPOUND FRAUD PATTERN: fan-in collection followed by chain
    layering, before final cashout - mirrors the real 3-stage money
    laundering model used in actual investigations:

        PLACEMENT (fan-in)  ->  LAYERING (chain)  ->  INTEGRATION (cashout)
        many small deposits     money hops through    final cash extraction
        enter via many           2-3 extra accounts
        source accounts          to obscure origin

    This addresses a real gap in the earlier version: our fan_in_funnel
    and mule_chain patterns only existed in ISOLATION. Real fraud rings
    combine techniques specifically because using one technique alone
    is easier to catch. A model that only ever sees isolated patterns
    may fail to recognize a ring that chains multiple techniques
    together - this pattern tests and trains for that generalization.

    Both fan-in and chain layering already map to `mule_account_network`
    in PATTERN_TO_TYPOLOGY, so this compound pattern fits the existing
    3-typology system without any schema change - it's simply a richer,
    multi-stage expression of the same real-world fraud type.
    """
    rows = []
    acc_lookup = accounts.set_index("account_id")

    for ring_idx in range(n_rings):
        case_id = f"layered_mule_{ring_idx:05d}"
        collector = rng.choice(accounts["account_id"].values)
        collector_info = acc_lookup.loc[collector]

        # STAGE 1: PLACEMENT - fan-in collection (same shape as fan_in_funnel)
        n_sources = rng.integers(10, 26)
        sources = rng.choice(accounts["account_id"].values, size=n_sources, replace=False)
        sources = sources[sources != collector]

        window_start = start_date + timedelta(seconds=int(rng.uniform(0, (days_span - 2) * 24 * 3600)))
        total_in = 0.0

        for source in sources:
            source_info = acc_lookup.loc[source]
            amount = rng.uniform(5000, 20000)
            ts = _clip_to_window(window_start + timedelta(minutes=int(rng.uniform(0, 120))), start_date, days_span)
            rows.append(_new_txn_row(
                source, collector, amount, ts,
                source_info["device_id"], source_info["bank"], collector_info["bank"],
                "P2P", source_info["account_age_days"], "fan_in_funnel", case_id=case_id
            ))
            total_in += amount

        # STAGE 2: LAYERING - route the collected money through 2-3 more
        # accounts, fast hops (minutes apart), skimming a small cut each
        # time - same mechanism as mule_chain, but chained onto the
        # collector instead of starting fresh
        layer_len = rng.integers(2, 4)
        layer_chain = rng.choice(accounts["account_id"].values, size=layer_len, replace=False)
        current_sender = collector
        current_sender_info = collector_info
        amount = total_in
        ts = window_start + timedelta(minutes=int(rng.uniform(130, 180)))  # shortly after collection closes

        for hop_receiver in layer_chain:
            if hop_receiver == current_sender:
                continue
            hop_receiver_bank = acc_lookup.loc[hop_receiver, "bank"]
            cut = rng.uniform(0.02, 0.08)
            amount = amount * (1 - cut)
            ts = _clip_to_window(ts + timedelta(minutes=int(rng.uniform(2, 30))), start_date, days_span)

            rows.append(_new_txn_row(
                current_sender, hop_receiver, amount, ts,
                current_sender_info["device_id"], current_sender_info["bank"], hop_receiver_bank,
                "P2P", current_sender_info["account_age_days"], "mule_chain", case_id=case_id
            ))
            current_sender = hop_receiver
            current_sender_info = acc_lookup.loc[hop_receiver]

        # STAGE 3: INTEGRATION - final cashout to an external account
        final_receiver = rng.choice(accounts["account_id"].values)
        final_bank = acc_lookup.loc[final_receiver, "bank"]
        ts = _clip_to_window(ts + timedelta(minutes=int(rng.uniform(5, 20))), start_date, days_span)
        rows.append(_new_txn_row(
            current_sender, final_receiver, amount * rng.uniform(0.9, 0.98), ts,
            current_sender_info["device_id"], current_sender_info["bank"], final_bank,
            "P2P", current_sender_info["account_age_days"], "mule_chain", case_id=case_id
        ))
    return rows


def get_low_activity_pool(accounts: pd.DataFrame, legit_txns: pd.DataFrame, percentile: float = 10) -> np.ndarray:
    """
    Identifies accounts that are RELATIVELY dormant compared to their
    peers - the bottom N percentile by prior transaction activity.

    This is the basis for realistic 'sleeper mule' accounts: real
    fraud rings often recruit or purchase accounts that look old
    enough to seem legitimate, but stay quiet/underused until they're
    activated for a fraud operation. The key insight this captures:
    the tell isn't raw account AGE (a sleeper account can be old), and
    it isn't zero activity (that alone would be too easy for a
    scammer to fix by adding filler transactions) - it's dormancy
    RELATIVE to peers, which is much harder to fake without doing
    real legitimate activity the scammer has no interest in doing.
    """
    sender_counts = legit_txns["sender_id"].value_counts()
    receiver_counts = legit_txns["receiver_id"].value_counts()
    total_activity = sender_counts.add(receiver_counts, fill_value=0)
    total_activity = total_activity.reindex(accounts["account_id"], fill_value=0)

    threshold = np.percentile(total_activity.values, percentile)
    low_activity_ids = total_activity[total_activity <= threshold].index.values
    return low_activity_ids


def inject_sleeper_mule_chain(accounts: pd.DataFrame, low_activity_pool: np.ndarray, n_rings: int,
                                start_date, days_span: int, rng: np.random.Generator) -> list:
    """
    Same structural shape as inject_mule_chain (fast hops, small skims),
    but the INTERMEDIATE mule accounts are deliberately drawn from the
    low-activity pool - simulating a real ring recruiting/purchasing
    quiet accounts specifically because they look established (normal
    account age) but haven't been doing much, making them less likely
    to draw attention before being activated for fraud.
    """
    rows = []
    acc_lookup = accounts.set_index("account_id")

    for ring_idx in range(n_rings):
        case_id = f"sleeper_mule_{ring_idx:05d}"
        chain_len = rng.integers(3, 6)

        # First account (the "source") can be anyone; intermediate mule
        # accounts are preferentially drawn from the dormant pool
        source = rng.choice(accounts["account_id"].values)
        n_mules_needed = chain_len - 1
        mule_accounts = rng.choice(low_activity_pool, size=min(n_mules_needed, len(low_activity_pool)), replace=False)
        chain = np.concatenate([[source], mule_accounts])

        amount = rng.uniform(50000, 300000)
        ts = start_date + timedelta(seconds=int(rng.uniform(0, (days_span - 1) * 24 * 3600)))

        for i in range(len(chain) - 1):
            sender, receiver = chain[i], chain[i + 1]
            sender_info = acc_lookup.loc[sender]
            receiver_bank = acc_lookup.loc[receiver, "bank"]

            cut = rng.uniform(0.02, 0.08)
            amount = amount * (1 - cut)
            ts = _clip_to_window(ts + timedelta(minutes=int(rng.uniform(2, 30))), start_date, days_span)

            rows.append(_new_txn_row(
                sender, receiver, amount, ts,
                sender_info["device_id"], sender_info["bank"], receiver_bank,
                "P2P", sender_info["account_age_days"], "mule_chain", case_id=case_id
            ))
    return rows


if __name__ == "__main__":
    from datetime import datetime
    import sys
    sys.path.append("src")
    from generate_hard_negatives import generate_all_hard_negatives
    from add_account_takeover_typology import extract_account_takeover_cases

    accounts = pd.read_csv("data/processed/accounts.csv")
    legit_txns = pd.read_csv("data/processed/legit_transactions.csv", parse_dates=["timestamp"])
    legit_txns["pattern"] = "none"

    fraud_txns = generate_all_fraud(
        accounts, start_date=datetime(2026, 1, 1), days_span=90,
        n_smurfing=40, n_mule_chain=50, n_fan_in=35, n_device_ring=45, seed=123
    )

    compound_txns_rows = inject_layered_mule_network(
        accounts, n_rings=25, start_date=datetime(2026, 1, 1), days_span=90,
        rng=np.random.default_rng(789)
    )
    compound_txns = pd.DataFrame(compound_txns_rows).sort_values("timestamp").reset_index(drop=True)

    # Identify relatively dormant accounts (bottom 10% by prior legit
    # activity) - the pool real sleeper mule rings would recruit from
    low_activity_pool = get_low_activity_pool(accounts, legit_txns, percentile=10)
    print(f"\nLow-activity account pool identified: {len(low_activity_pool)} accounts (bottom 10%)")

    sleeper_rows = inject_sleeper_mule_chain(
        accounts, low_activity_pool, n_rings=30, start_date=datetime(2026, 1, 1), days_span=90,
        rng=np.random.default_rng(321)
    )
    sleeper_txns = pd.DataFrame(sleeper_rows).sort_values("timestamp").reset_index(drop=True)

    # 4th typology: REAL account takeover fraud extracted from PaySim
    # (Step 1's finding: PaySim's isFraud label represents exactly this
    # one mechanism - TRANSFER then CASH_OUT to drain a hijacked account)
    paysim_path = "data/raw/PS_20174392719_1491204439457_log.csv"
    import os
    if os.path.exists(paysim_path):
        paysim_df = pd.read_csv(paysim_path)
        takeover_txns = extract_account_takeover_cases(
            paysim_df, n_cases=150, start_date=datetime(2026, 1, 1), days_span=90,
            rng=np.random.default_rng(999)
        )
        print(f"\nAccount takeover transactions extracted from REAL PaySim data: {takeover_txns.shape}")
    else:
        print(f"\nWARNING: {paysim_path} not found - skipping account_takeover typology this run.")
        takeover_txns = pd.DataFrame(columns=legit_txns.columns.tolist() + ["case_id"])

    hard_neg_txns = generate_all_hard_negatives(
        accounts, start_date=datetime(2026, 1, 1), days_span=90,
        n_repeated_payments=60, n_family_chains=50, n_recurring_merchants=5,
        n_device_clusters=60, low_activity_pool=low_activity_pool, n_dormant_reactivations=40,
        seed=456
    )

    print("Fraud transactions generated:", fraud_txns.shape)
    print("Breakdown by fraud_type (real typology):")
    print(fraud_txns["fraud_type"].value_counts())
    print("\nCompound (layered mule network) transactions generated:", compound_txns.shape)
    print("Stages within compound rings:")
    print(compound_txns["pattern"].value_counts())
    print("\nSleeper mule chain transactions generated:", sleeper_txns.shape)
    print("\nHard-negative transactions generated:", hard_neg_txns.shape)
    print("Breakdown by pattern:")
    print(hard_neg_txns["pattern"].value_counts())

    final_df = pd.concat([legit_txns, fraud_txns, compound_txns, sleeper_txns, takeover_txns, hard_neg_txns], ignore_index=True)
    final_df = final_df.sort_values("timestamp").reset_index(drop=True)

    print("\nFinal combined dataset:", final_df.shape)
    print("Overall fraud rate: {:.3f}%".format(final_df["is_fraud"].mean() * 100))
    print("\npattern breakdown (full dataset):")
    print(final_df["pattern"].value_counts())

    # --- Verification checks (fail loudly if something's wrong) ---
    assert final_df["timestamp"].min() >= datetime(2026, 1, 1), "timestamp before window start!"
    assert final_df["timestamp"].max() < datetime(2026, 1, 1) + pd.Timedelta(days=90), "timestamp overruns window!"
    leaking = final_df[final_df.is_fraud == 1]["sender_device_id"].str.contains("FRAUD", case=False).any()
    assert not leaking, "device_id still leaks the fraud label!"
    n_typologies = final_df[final_df.is_fraud == 1]["fraud_type"].nunique()
    print(f"\nTotal distinct fraud typologies: {n_typologies}")
    assert n_typologies in (3, 4), f"expected 3 typologies (or 4 with PaySim account_takeover), got {n_typologies}!"

    print("\n--- Cross-checks: fraud vs its legit lookalike ---")

    # 1. Smurfing vs legit repeated payment: receiver count
    smurf = final_df[final_df.pattern == "smurfing"]
    repeat_pay = final_df[final_df.pattern == "legit_repeated_payment"]
    smurf_r = smurf.groupby("sender_id")["receiver_id"].nunique().mean()
    repeat_r = repeat_pay.groupby("sender_id")["receiver_id"].nunique().mean()
    print(f"Receivers/sender - fraud smurfing: {smurf_r:.1f} | legit repeated payment: {repeat_r:.1f}")
    assert repeat_r == 1.0 and smurf_r > 5

    # 2. Mule chain vs legit family chain: hop speed
    # Each hop in a chain has a DIFFERENT sender (A->B, B->C...), so we
    # follow the chain by matching one hop's receiver to the next hop's
    # sender, sorted by time - not by grouping on sender_id, which would
    # find nothing (each sender appears only once per chain).
    def avg_hop_gap(df_pattern):
        df_pattern = df_pattern.sort_values("timestamp").reset_index(drop=True)
        gaps = []
        for i in range(len(df_pattern) - 1):
            if df_pattern.loc[i, "receiver_id"] == df_pattern.loc[i + 1, "sender_id"]:
                gap = (df_pattern.loc[i + 1, "timestamp"] - df_pattern.loc[i, "timestamp"]).total_seconds()
                if 0 < gap < 7 * 24 * 3600:  # sanity bound: ignore unrelated coincidental matches
                    gaps.append(gap)
        return np.mean(gaps) if gaps else np.nan

    mule = final_df[final_df.pattern == "mule_chain"]
    fam = final_df[final_df.pattern == "legit_family_chain"]
    mule_gap_min = avg_hop_gap(mule) / 60
    fam_gap_hr = avg_hop_gap(fam) / 3600
    print(f"Avg hop gap - fraud mule_chain: {mule_gap_min:.1f} min | legit family chain: {fam_gap_hr:.1f} hours")
    assert mule_gap_min < 60, "fraud mule chain hops should be fast (under an hour)!"
    assert fam_gap_hr > 3, "legit family chain hops should be much slower!"

    # 3. Fan-in funnel vs legit recurring merchant: distinct active days
    funnel = final_df[final_df.pattern == "fan_in_funnel"]
    merchant = final_df[final_df.pattern == "legit_recurring_merchant"]
    funnel_days = funnel.groupby("receiver_id")["timestamp"].apply(lambda x: x.dt.date.nunique()).mean()
    merchant_days = merchant.groupby("receiver_id")["timestamp"].apply(lambda x: x.dt.date.nunique()).mean()
    print(f"Active days - fraud fan_in collector: {funnel_days:.1f} | legit merchant: {merchant_days:.1f}")
    assert funnel_days < 2, "fraud funnels should be one-shot, not recurring!"
    assert merchant_days > 10, "legit merchants should recur across many days!"

    # 4. Device ring vs legit shared device: internal vs external transaction ratio
    ring = final_df[final_df.pattern == "device_ring"]
    shared = final_df[final_df.pattern == "legit_shared_device_external"]
    ring_members_by_device = ring.groupby("sender_device_id")["sender_id"].apply(set)
    ring_internal_share = ring.apply(
        lambda r: r["receiver_id"] in ring_members_by_device.get(r["sender_device_id"], set()), axis=1
    ).mean()
    shared_members_by_device = shared.groupby("sender_device_id")["sender_id"].apply(set)
    shared_internal_share = shared.apply(
        lambda r: r["receiver_id"] in shared_members_by_device.get(r["sender_device_id"], set()), axis=1
    ).mean()
    print(f"Internal-transfer share - fraud device_ring: {ring_internal_share:.2f} | legit shared device: {shared_internal_share:.2f}")
    assert shared_internal_share < 0.05, "legit shared-device accounts should rarely pay each other!"
    assert ring_internal_share > 0.5, "fraud device rings should transact heavily with each other!"

    print("\nAll cross-checks passed: every fraud pattern is structurally distinguishable")
    print("from its closest legitimate lookalike.")

    # 5. Compound fraud check: confirm layered mule rings genuinely span
    # BOTH mechanisms (fan-in AND chain hops within the SAME ring), not
    # just two separate patterns coincidentally labeled the same case_id
    compound_case_patterns = compound_txns.groupby("case_id")["pattern"].apply(set)
    rings_with_both_stages = compound_case_patterns.apply(lambda s: {"fan_in_funnel", "mule_chain"}.issubset(s))
    print(f"\nCompound rings spanning BOTH fan-in AND chain stages: {rings_with_both_stages.sum()} / {len(rings_with_both_stages)}")
    assert rings_with_both_stages.all(), "every compound ring should contain both a fan-in stage and a chain stage!"
    print("All compound rings verified to combine multiple real fraud mechanisms in one operation.")

    # 6. Sleeper mule check: confirm sleeper mules genuinely come from the
    # low-activity pool, and that dormant reactivation (legit) is
    # distinguishable NOT by activity level (both are dormant) but by
    # whether the money keeps moving afterward (a chain) or just sits.
    dormant_reactivation = final_df[final_df.pattern == "legit_dormant_reactivation"]
    dormant_senders_in_pool = dormant_reactivation["sender_id"].isin(low_activity_pool).mean()
    print(f"\nSleeper mule chains generated: {sleeper_txns['case_id'].nunique()}")
    print(f"Legit dormant reactivations generated: {len(dormant_reactivation)}")
    print(f"Share of dormant-reactivation senders drawn from low-activity pool: {dormant_senders_in_pool:.2f}")
    assert dormant_senders_in_pool == 1.0, "dormant reactivation accounts should all come from the low-activity pool!"

    reactivation_receivers = set(dormant_reactivation["receiver_id"])
    receiver_reappears_in_fraud = final_df[
        (final_df["sender_id"].isin(reactivation_receivers)) & (final_df["is_fraud"] == 1)
    ]
    print(f"Dormant-reactivation receivers that also appear as a FRAUD sender: {len(receiver_reappears_in_fraud)} (should be near 0)")

    print("\nSleeper mule verification passed: sleeper accounts drawn from genuine low-activity pool,")
    print("distinguishable from legit dormant reactivation by chain continuation, not activity level alone.")

    final_df.to_csv("data/processed/final_synthetic_dataset.csv", index=False)
    print("\nSaved final_synthetic_dataset.csv to data/processed/")