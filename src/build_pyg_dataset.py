"""
build_pyg_dataset.py

STEP 5, PART B: Converts our graph + features into PyTorch Geometric
(PyG) tensors - the format GraphSAGE/GCN actually trains on.

FRAMING DECISION (locked in with user): we classify TRANSACTIONS
(edges), not accounts (nodes) - this keeps a direct, fair comparison
to Step 4's baseline (0.830 macro-F1), which also classified
individual transactions. Account-level risk rollup happens LATER in
Step 7, by aggregating this model's transaction-level predictions -
not as a separate model here.

WHAT A PyG Data OBJECT NEEDS FOR EDGE CLASSIFICATION:
  x            - node feature matrix [num_nodes, num_node_features]
                  (per-ACCOUNT features: age, graph structure)
  edge_index   - [2, num_edges] tensor: which node connects to which
  edge_attr    - [num_edges, num_edge_features] per-TRANSACTION
                  features (amount, timing, etc. - reused from Step 4)
  edge_label   - [num_edges] the target: which of 5 classes this
                  transaction belongs to (not a standard PyG field
                  name - we attach it manually since PyG doesn't
                  built-in support edge classification the way it
                  does node classification)
  train_mask / test_mask (on EDGES) - same time-based split boundary
                  as Step 4, so the comparison stays fair

WHY NODE FEATURES MATTER EVEN THOUGH WE'RE CLASSIFYING EDGES:
GraphSAGE/GCN work by first computing a NODE EMBEDDING for every
account (by aggregating information from its neighbors, several
hops deep) - THIS is where the graph structure actually gets used.
Then, to classify a transaction (an edge), the model combines the
sender's embedding + receiver's embedding + the edge's own features.
So node features need to capture "what does this account look like",
and the message-passing process is what lets a device ring's dense
clustering actually influence the embeddings of its member accounts.
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


def build_pyg_edge_classification_dataset(features_path: str, node_graph_features_path: str,
                                             accounts_path: str, split_frac: float = 0.7):
    df = pd.read_csv(features_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")
    df = df.sort_values("timestamp").reset_index(drop=True)

    node_graph_feat = pd.read_csv(node_graph_features_path)
    accounts = pd.read_csv(accounts_path)

    # --- 1. Build the account_id -> integer node index mapping ---
    # PyG requires nodes to be indexed 0..N-1, not string IDs
    all_accounts = pd.concat([df["sender_id"], df["receiver_id"]]).unique()
    account_to_idx = {acc: i for i, acc in enumerate(all_accounts)}
    num_nodes = len(all_accounts)
    print(f"Total nodes (accounts): {num_nodes}")

    # --- 2. Build node feature matrix ---
    # Combine: account_age (from accounts.csv) + graph structural
    # features (in_degree, out_degree, clustering_coefficient - from
    # Step 5 Part A). This is per-ACCOUNT, not per-transaction.
    node_df = pd.DataFrame({"account_id": all_accounts})
    node_df = node_df.merge(accounts[["account_id", "account_age_days"]], on="account_id", how="left")
    node_df = node_df.merge(node_graph_feat, on="account_id", how="left")
    node_df = node_df.fillna(0)
    node_df["node_idx"] = node_df["account_id"].map(account_to_idx)
    node_df = node_df.sort_values("node_idx").reset_index(drop=True)

    node_feature_cols = ["account_age_days", "in_degree", "out_degree", "clustering_coefficient", "total_degree"]
    x = torch.tensor(node_df[node_feature_cols].values, dtype=torch.float)
    print(f"Node feature matrix shape: {x.shape} (features: {node_feature_cols})")

    # --- 3. Build edge_index (connectivity) ---
    src = df["sender_id"].map(account_to_idx).values
    dst = df["receiver_id"].map(account_to_idx).values
    edge_index = torch.tensor(np.array([src, dst]), dtype=torch.long)
    print(f"Edge index shape: {edge_index.shape}")

    # --- 4. Build edge_attr (per-transaction features, reused from Step 4) ---
    edge_feature_cols = [
        "log_amount", "same_bank", "hour_of_day", "is_business_hours",
        "sender_prior_txn_count", "sender_distinct_receivers_so_far",
        "seconds_since_sender_last_txn", "distinct_receivers_last_10",
        "receiver_prior_txn_count", "receiver_active_days_so_far",
        "amount_vs_sender_avg_ratio",
    ]
    txn_type_cols = [c for c in df.columns if c.startswith("txn_type_")]
    edge_feature_cols += txn_type_cols
    edge_feature_cols = [c for c in edge_feature_cols if c in df.columns]

    edge_features_df = df[edge_feature_cols].fillna(0).astype(np.float32)
    edge_attr = torch.tensor(edge_features_df.values, dtype=torch.float)
    print(f"Edge feature matrix shape: {edge_attr.shape} (features: {len(edge_feature_cols)} columns)")

    # --- 5. Build edge labels (the 5-class fraud_type target) ---
    class_names = sorted(df["fraud_type"].unique())
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    edge_label = torch.tensor(df["fraud_type"].map(class_to_idx).values, dtype=torch.long)
    print(f"Edge labels shape: {edge_label.shape}, classes: {class_names}")

    # --- 6. Time-based train/test split on EDGES - SAME boundary logic as Step 4 ---
    split_idx = int(len(df) * split_frac)
    split_time = df.iloc[split_idx]["timestamp"]
    train_mask = torch.tensor((df["timestamp"] < split_time).values, dtype=torch.bool)
    test_mask = torch.tensor((df["timestamp"] >= split_time).values, dtype=torch.bool)
    print(f"Split time: {split_time}")
    print(f"Train edges: {train_mask.sum().item()}, Test edges: {test_mask.sum().item()}")

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.edge_label = edge_label
    data.train_mask = train_mask
    data.test_mask = test_mask
    data.class_names = class_names
    # account_to_idx is saved separately (not attached to `data`) purely
    # so printing `data` stays readable - it's still saved to disk below
    # for Step 6/7 to use when it needs to map predictions back to
    # actual account IDs (e.g. for the account-level rollup planned later)

    return data, account_to_idx


if __name__ == "__main__":
    data, account_to_idx = build_pyg_edge_classification_dataset(
        features_path="data/processed/features_dataset.csv",
        node_graph_features_path="data/processed/node_graph_features.csv",
        accounts_path="data/processed/accounts.csv",
        split_frac=0.7,
    )

    print(f"\n{'='*60}\nFinal PyG Data object\n{'='*60}")
    print(data)

    # --- Verification checks ---
    assert data.x.shape[0] == len(account_to_idx), "node feature count should match number of accounts!"
    assert data.edge_index.shape[1] == data.edge_attr.shape[0] == data.edge_label.shape[0], \
        "edge_index, edge_attr, and edge_label must all have the same number of edges!"
    assert not torch.isnan(data.x).any(), "node features contain NaN!"
    assert not torch.isnan(data.edge_attr).any(), "edge features contain NaN!"
    assert (data.train_mask.sum() + data.test_mask.sum()) == data.edge_index.shape[1], \
        "train + test masks should cover every edge exactly once!"

    print("\nAll verification checks passed: shapes consistent, no NaNs, masks cover all edges.")

    torch.save(data, "data/processed/pyg_graph_data.pt")
    torch.save(account_to_idx, "data/processed/account_to_idx.pt")
    print("\nSaved pyg_graph_data.pt and account_to_idx.pt to data/processed/")