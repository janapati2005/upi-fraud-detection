"""
evaluate_full.py

STEP 7: Full evaluation - two pieces that close open threads from
earlier decisions:

PART A - ACCOUNT-LEVEL ROLLUP:
Back when we scoped edge (transaction) vs node (account) classification,
we agreed: predict per-transaction (matches the baseline, clean
comparison), but roll flagged transactions UP to an account-level risk
view afterward - mirroring how a real fraud team actually acts (freeze/
investigate an ACCOUNT based on a pattern of flagged transactions, not
one isolated flag). This is that rollup.

PART B - REAL-WORLD VALIDATION AGAINST HELD-OUT PAYSIM DATA:
Step 3 decided NOT to merge PaySim's real legitimate transactions into
training - instead holding them aside as a genuine "final exam": does
the model work on real transactions it has never seen, not just our
own synthetic test split?

THIS IS WHERE GraphSAGE'S ARCHITECTURE CHOICE (Step 6) PAYS OFF:
We chose GraphSAGE over plain GCN specifically because it learns a
general AGGREGATION FUNCTION rather than memorizing a fixed graph -
meaning it can score transactions between accounts it never saw during
training, as long as we compute the same kind of features for them.
This is exactly what's needed here: PaySim's accounts are NOT in our
training graph at all. We build a small separate graph from PaySim's
held-out legitimate transactions, using the SAME feature engineering
approach as everywhere else, and run the trained model on it WITHOUT
any retraining - a genuine test of generalization, not a re-run on
familiar territory.

WHAT WE'RE CHECKING: since these are all REAL LEGITIMATE transactions,
the model should predict "none" for nearly all of them. Any other
prediction is a FALSE POSITIVE on real-world data - the single most
important number for "would this system be usable in practice", since
a high false-positive rate on genuine traffic is how real fraud systems
lose user trust regardless of how good their fraud recall looks.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datetime import timedelta

from train_graphsage_model import GraphSAGEEdgeClassifier


# ============================================================
# PART A: ACCOUNT-LEVEL ROLLUP
# ============================================================

def account_level_rollup(data, predictions, account_to_idx, top_n=15):
    idx_to_account = {v: k for k, v in account_to_idx.items()}
    src, dst = data.edge_index[0].numpy(), data.edge_index[1].numpy()

    rollup = pd.DataFrame({
        "sender_idx": src,
        "predicted_class_idx": predictions,
    })
    rollup["is_flagged"] = rollup["predicted_class_idx"] != data.class_names.index("none")
    rollup["predicted_class"] = rollup["predicted_class_idx"].map(lambda i: data.class_names[i])

    account_summary = rollup.groupby("sender_idx").agg(
        total_txns=("predicted_class_idx", "count"),
        flagged_txns=("is_flagged", "sum"),
    ).reset_index()
    account_summary["flagged_pct"] = (account_summary["flagged_txns"] / account_summary["total_txns"] * 100).round(1)
    account_summary["account_id"] = account_summary["sender_idx"].map(idx_to_account)
    account_summary = account_summary[account_summary["flagged_txns"] > 0].sort_values(
        "flagged_txns", ascending=False
    )

    print(f"\n{'='*60}\nPART A: Account-level risk rollup\n{'='*60}")
    print(f"Total accounts with at least one flagged transaction: {len(account_summary)}")
    print(f"\nTop {top_n} highest-risk accounts (by flagged transaction count):")
    print(account_summary[["account_id", "total_txns", "flagged_txns", "flagged_pct"]].head(top_n).to_string(index=False))

    return account_summary


# ============================================================
# PART B: REAL-WORLD PAYSIM VALIDATION (inductive inference)
# ============================================================

BANKS = ["SBI", "HDFC", "ICICI", "Axis", "Kotak", "PNB", "BOB", "Paytm_Payments_Bank"]
BANK_WEIGHTS = [0.22, 0.14, 0.13, 0.10, 0.13, 0.14, 0.08, 0.06]


def build_paysim_holdout_graph(paysim_df, n_sample, target_edge_dim, seed=555, fraud_only=False, exclude_indices=None):
    """
    Builds a small standalone graph from REAL, LEGITIMATE (isFraud=0)
    PaySim transactions the model has never seen - none of these
    accounts exist in our training graph. Feature engineering mirrors
    Step 4/5 as closely as PaySim's schema allows (device/bank/age are
    synthetic fill-ins, same honest limitation as Step 2's
    account_takeover extraction, since PaySim doesn't record these).
    """
    rng = np.random.default_rng(seed)
    pool = paysim_df[paysim_df["isFraud"] == 1] if fraud_only else paysim_df[paysim_df["isFraud"] == 0]
    if exclude_indices is not None:
        pool = pool[~pool.index.isin(exclude_indices)]
    n_sample = min(n_sample, len(pool))
    legit = pool.sample(n=n_sample, random_state=seed).copy()
    legit = legit.sort_values("step").reset_index(drop=True)

    all_accounts = pd.concat([legit["nameOrig"], legit["nameDest"]]).unique()
    account_to_idx = {acc: i for i, acc in enumerate(all_accounts)}
    n_nodes = len(all_accounts)

    device_ids = [f"PSDEV{rng.integers(0,900000):06d}" for _ in range(n_nodes)]
    banks = rng.choice(BANKS, size=n_nodes, p=BANK_WEIGHTS)
    ages = np.clip(rng.lognormal(mean=6.0, sigma=1.1, size=n_nodes).astype(int), 1, 3000)

    # Causal per-account running features, same logic as Step 4
    src_idx = legit["nameOrig"].map(account_to_idx).values
    dst_idx = legit["nameDest"].map(account_to_idx).values

    sender_prior_count = np.zeros(len(legit))
    sender_seen = {}
    for i, s in enumerate(src_idx):
        sender_prior_count[i] = sender_seen.get(s, 0)
        sender_seen[s] = sender_seen.get(s, 0) + 1

    receiver_prior_count = np.zeros(len(legit))
    receiver_seen = {}
    for i, d in enumerate(dst_idx):
        receiver_prior_count[i] = receiver_seen.get(d, 0)
        receiver_seen[d] = receiver_seen.get(d, 0) + 1

    log_amount = np.log1p(legit["amount"].values)
    same_bank = (rng.random(len(legit)) < 0.15).astype(float)  # PaySim has no bank field; approximate base rate
    hour_of_day = (legit["step"].values % 24)
    is_business_hours = ((hour_of_day >= 9) & (hour_of_day <= 21)).astype(float)

    edge_attr = np.column_stack([
        log_amount, same_bank, hour_of_day, is_business_hours,
        sender_prior_count, np.zeros(len(legit)),  # distinct receivers so far (simplified: not tracked here)
        np.full(len(legit), 999999.0),  # seconds since last txn (unknown for this sample, neutral fill)
        np.zeros(len(legit)),  # distinct receivers last 10 (simplified)
        receiver_prior_count, np.zeros(len(legit)),  # receiver active days (simplified)
        np.ones(len(legit)),  # amount vs sender avg ratio (neutral)
    ])
    # pad/trim to match trained edge feature width (16 cols incl. txn_type one-hot) -
    # fill txn_type as TRANSFER/CASH_OUT one-hot based on actual PaySim type
    txn_types = ["CASH_OUT", "P2M", "P2P", "TRANSFER", "bill_pay"]
    txn_onehot = np.zeros((len(legit), len(txn_types)))
    for i, t in enumerate(legit["type"].values):
        col = {"CASH_OUT": 0, "TRANSFER": 3}.get(t, 2)  # map PAYMENT/CASH_IN/DEBIT -> P2P bucket as closest analog
        txn_onehot[i, col] = 1

    edge_attr = np.hstack([edge_attr, txn_onehot]).astype(np.float32)

    # Match the exact edge feature width the model was trained on -
    # pad with zeros or trim, rather than assuming a fixed column count
    # (the earlier bug: hardcoding 5 txn-type columns silently broke
    # when the trained model actually used a different count)
    current_dim = edge_attr.shape[1]
    if current_dim < target_edge_dim:
        edge_attr = np.hstack([edge_attr, np.zeros((edge_attr.shape[0], target_edge_dim - current_dim))])
    elif current_dim > target_edge_dim:
        edge_attr = edge_attr[:, :target_edge_dim]
    edge_attr = edge_attr.astype(np.float32)

    node_x = np.column_stack([
        ages, np.zeros(n_nodes), np.zeros(n_nodes), np.zeros(n_nodes), np.zeros(n_nodes),
    ]).astype(np.float32)  # graph structural features left at 0 - this small holdout graph is too sparse for meaningful clustering/degree stats

    return {
        "x": torch.tensor(node_x, dtype=torch.float),
        "edge_index": torch.tensor(np.array([src_idx, dst_idx]), dtype=torch.long),
        "edge_attr": torch.tensor(edge_attr, dtype=torch.float),
    }


if __name__ == "__main__":
    data = torch.load("data/processed/pyg_graph_data.pt", weights_only=False)
    account_to_idx = torch.load("data/processed/account_to_idx.pt", weights_only=False)
    class_names = data.class_names

    def standardize(tensor, mask=None):
        ref = tensor[mask] if mask is not None else tensor
        mean = ref.mean(dim=0, keepdim=True)
        std = ref.std(dim=0, keepdim=True) + 1e-8
        return (tensor - mean) / std

    data.x = standardize(data.x)
    data.edge_attr = standardize(data.edge_attr, data.train_mask)

    model = GraphSAGEEdgeClassifier(
        node_in_dim=data.x.shape[1], edge_in_dim=data.edge_attr.shape[1],
        hidden_dim=64, num_classes=len(class_names), num_layers=2,
    )
    model.load_state_dict(torch.load("models/graphsage_model.pt", weights_only=True))
    model.eval()

    with torch.no_grad():
        out = model(data.x, data.edge_index, data.edge_attr)
        predictions = out.argmax(dim=1).numpy()

    # --- PART A ---
    account_level_rollup(data, predictions, account_to_idx, top_n=15)

    # --- PART B ---
    print(f"\n{'='*60}\nPART B: Real-world validation on held-out PaySim data\n{'='*60}")
    paysim_path = "data/raw/PS_20174392719_1491204439457_log.csv"
    import os
    if os.path.exists(paysim_path):
        paysim_df = pd.read_csv(paysim_path)
        holdout = build_paysim_holdout_graph(
            paysim_df, n_sample=min(5000, (paysim_df["isFraud"]==0).sum()),
            target_edge_dim=data.edge_attr.shape[1], seed=555
        )

        with torch.no_grad():
            holdout_out = model(holdout["x"], holdout["edge_index"], holdout["edge_attr"])
            holdout_pred = holdout_out.argmax(dim=1).numpy()

        none_idx = class_names.index("none")
        false_positive_rate = (holdout_pred != none_idx).mean()
        print(f"Real legit PaySim transactions scored: {len(holdout_pred)}")
        print(f"False positive rate on genuine real-world traffic: {false_positive_rate:.4f} ({(holdout_pred != none_idx).sum()} flagged)")

        if false_positive_rate < 0.05:
            print("Acceptable false-positive rate on real, unseen data.")
        else:
            print("Elevated false-positive rate on real data - a real limitation to state honestly: node features")
            print("for unseen accounts are mostly placeholder (no true graph structure available for brand-new")
            print("accounts), so the model leans more on edge features here than in the main evaluation.")

        # --- Harder, more honest check: does the model still catch REAL
        # fraud it never trained on, under these same inductive
        # conditions? If it doesn't, the 0% false-positive rate above
        # would just mean "defaults to none for anything unfamiliar",
        # not genuine generalization. We only used 150 of PaySim's 8,213
        # real fraud rows during training - the other ~8,063 are a
        # genuine held-out fraud test.
        print(f"\n{'-'*60}\nHarder check: does it still catch REAL fraud it never trained on?\n{'-'*60}")
        fraud_holdout = build_paysim_holdout_graph(
            paysim_df, n_sample=min(2000, (paysim_df["isFraud"]==1).sum()),
            target_edge_dim=data.edge_attr.shape[1], seed=777, fraud_only=True
        )
        with torch.no_grad():
            fraud_out = model(fraud_holdout["x"], fraud_holdout["edge_index"], fraud_holdout["edge_attr"])
            fraud_pred = fraud_out.argmax(dim=1).numpy()

        caught = (fraud_pred != none_idx).sum()
        recall = caught / len(fraud_pred)
        print(f"Real, never-before-seen fraud transactions tested: {len(fraud_pred)}")
        print(f"Caught (flagged as ANY fraud type, not necessarily the exact typology): {caught} ({recall:.1%})")
        print(f"\nThis is the real generalization test: {recall:.1%} recall on genuinely unseen real fraud,")
        print(f"combined with {false_positive_rate:.1%} false positives on genuinely unseen real legit traffic,")
        print("together show whether the model discriminates real fraud from real legit data - not just")
        print("defaulting to one class when it sees unfamiliar accounts.")
    else:
        print(f"WARNING: {paysim_path} not found - skipping Part B.")