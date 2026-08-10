"""
build_graph.py

STEP 5, PART A: Constructs the transaction graph using NetworkX.

WHY NETWORKX FIRST, NOT PYTORCH GEOMETRIC DIRECTLY:
NetworkX is slower but human-inspectable - we can directly query
"how connected is this account" and visually/numerically confirm
fraud patterns actually look different in graph terms BEFORE
converting to the tensor format a neural network needs. If we skipped
straight to PyTorch Geometric and the graph model performed badly, we
wouldn't know if that's because graphs don't help here, or because we
built the graph wrong. This step removes that ambiguity up front.

GRAPH DESIGN:
  - Nodes = accounts (20,000)
  - Edges = transactions, DIRECTED (sender -> receiver), since money
    flow direction matters (who sent to whom, not just "connected")
  - Multiple transactions between the same two accounts become a
    MultiDiGraph edge (NetworkX supports parallel edges) - we don't
    collapse repeat transactions into one edge, since the COUNT and
    TIMING of repeated transactions is itself signal (this is exactly
    what separates fraud smurfing from its legit lookalike - see
    Step 2's hard-negative audit)

THE KEY VALIDATION THIS FILE PERFORMS:
For our weakest baseline result (fake_qr_funnel / device_ring, 0.391
F1 in Step 4), we check whether these accounts show unusually high
LOCAL CLUSTERING - i.e., do a fraud ring's neighbors also tend to be
connected to each other, forming a dense little cluster, versus a
normal account's neighbors (friends, merchants) which are NOT
typically connected to each other at all. If device rings show high
clustering, that's proof a graph model has a real structural signal
to find that the baseline literally could not see.
"""

import pandas as pd
import networkx as nx
import numpy as np


def build_transaction_graph(df: pd.DataFrame) -> nx.MultiDiGraph:
    """
    Builds a directed multigraph: one node per account, one edge per
    transaction (parallel edges allowed - repeated transactions
    between the same pair are NOT collapsed, since repetition count
    and timing are meaningful signal, not noise to be deduplicated).
    """
    G = nx.MultiDiGraph()

    # Add all accounts as nodes first (including ones that might only
    # ever be a receiver and never a sender, or vice versa)
    all_accounts = pd.concat([df["sender_id"], df["receiver_id"]]).unique()
    G.add_nodes_from(all_accounts)

    # Add each transaction as a directed edge, carrying its key
    # attributes so we can inspect/filter the graph by them later
    for _, row in df.iterrows():
        G.add_edge(
            row["sender_id"], row["receiver_id"],
            amount=row["amount"], timestamp=row["timestamp"],
            is_fraud=row["is_fraud"], fraud_type=row["fraud_type"],
            pattern=row.get("pattern", "none"),
        )

    return G


def compute_node_graph_features(G: nx.MultiDiGraph) -> pd.DataFrame:
    """
    Computes per-account structural features FROM THE GRAPH ITSELF -
    these are fundamentally different from Step 4's tabular features,
    because they require seeing the WHOLE neighborhood, not just one
    account's own transaction history:

      in_degree / out_degree     - how many distinct accounts connect
                                     to/from this account (already
                                     partially captured in Step 4, but
                                     now computed on the TRUE graph
                                     rather than a rolling window)
      clustering_coefficient      - THE KEY NEW SIGNAL: do this
                                     account's neighbors also connect
                                     to EACH OTHER? A high value means
                                     "I'm part of a tight cluster" -
                                     exactly what a device ring looks
                                     like, and exactly what NO
                                     single-row tabular feature can
                                     express.
    """
    # Clustering coefficient requires an undirected simple graph
    # (parallel edges and direction don't apply to this specific metric)
    G_simple_undirected = nx.Graph(G)  # collapses parallel edges, drops direction

    in_degree = dict(G.in_degree())
    out_degree = dict(G.out_degree())
    clustering = nx.clustering(G_simple_undirected)

    features = pd.DataFrame({
        "account_id": list(G.nodes()),
    })
    features["in_degree"] = features["account_id"].map(in_degree)
    features["out_degree"] = features["account_id"].map(out_degree)
    features["clustering_coefficient"] = features["account_id"].map(clustering)
    features["total_degree"] = features["in_degree"] + features["out_degree"]

    return features


if __name__ == "__main__":
    df = pd.read_csv("data/processed/final_synthetic_dataset.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")

    print("Building transaction graph...")
    G = build_transaction_graph(df)
    print(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print("\nComputing per-account graph structural features...")
    node_features = compute_node_graph_features(G)
    print(node_features.describe())

    # --- THE KEY VALIDATION: do device_ring (fake_qr_funnel) accounts
    # show meaningfully higher clustering than ordinary accounts? ---
    device_ring_accounts = set(
        df[df["pattern"] == "device_ring"]["sender_id"]
    ) | set(df[df["pattern"] == "device_ring"]["receiver_id"])

    ordinary_accounts = set(df[df["pattern"] == "none"]["sender_id"]) - device_ring_accounts

    device_ring_clustering = node_features[
        node_features["account_id"].isin(device_ring_accounts)
    ]["clustering_coefficient"].mean()
    ordinary_clustering = node_features[
        node_features["account_id"].isin(ordinary_accounts)
    ]["clustering_coefficient"].mean()

    print(f"\n{'='*60}\nKEY VALIDATION: Does the graph structurally expose device rings?\n{'='*60}")
    print(f"Avg clustering coefficient - device ring accounts: {device_ring_clustering:.4f}")
    print(f"Avg clustering coefficient - ordinary accounts:    {ordinary_clustering:.4f}")

    if device_ring_clustering > ordinary_clustering * 2:
        print("\n CONFIRMED: device ring accounts show substantially higher clustering.")
        print("This is a real structural signal NO row-level tabular model could see -")
        print("exactly the gap the baseline's weak 0.391 F1 on fake_qr_funnel predicted.")
    else:
        print("\n WARNING: clustering difference is weaker than expected - worth investigating")
        print("before assuming the graph model will outperform the baseline on this typology.")

    # Also check legit shared-device-external accounts for comparison -
    # they should NOT show the same elevated clustering (that was the
    # whole point of that hard negative in Step 2)
    shared_device_legit_accounts = set(
        df[df["pattern"] == "legit_shared_device_external"]["sender_id"]
    )
    legit_shared_clustering = node_features[
        node_features["account_id"].isin(shared_device_legit_accounts)
    ]["clustering_coefficient"].mean()
    print(f"\nAvg clustering coefficient - legit shared-device accounts: {legit_shared_clustering:.4f}")
    print("(should be much closer to 'ordinary' than to 'device ring', confirming")
    print("the graph itself - not just our injected labels - distinguishes fraud from its lookalike)")

    node_features.to_csv("data/processed/node_graph_features.csv", index=False)
    print("\nSaved node_graph_features.csv to data/processed/")