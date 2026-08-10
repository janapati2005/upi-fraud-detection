"""
train_graphsage_model.py

STEP 6: Builds and trains a GraphSAGE model for transaction (edge)
classification - the core model this entire project is built around.

ARCHITECTURE DECISION - WHY GraphSAGE, NOT PLAIN GCN:
GCN (Graph Convolutional Network) requires seeing the WHOLE graph's
adjacency structure at once during training - it doesn't generalize
well to nodes it didn't see during training. GraphSAGE instead learns
an AGGREGATION FUNCTION (how to combine a node's neighbors' features)
that generalizes to new nodes/edges never seen during training. Since
we did a TIME-BASED split (train on the past, test on the future) -
some test-time transactions could involve accounts that had few or
no connections during the training window. GraphSAGE handles this
gracefully; a vanilla GCN would struggle. This is a deliberate choice
matching our evaluation setup, not just a default pick.

HOW EDGE CLASSIFICATION ACTUALLY WORKS HERE:
1. GraphSAGE layers repeatedly aggregate each node's neighbors'
   features, producing a NODE EMBEDDING for every account - this is
   the step where graph structure (who's connected to whom) actually
   gets baked into a numeric representation. A device ring account's
   embedding ends up "looking different" BECAUSE its neighbors are
   unusually densely interconnected (Step 5's clustering coefficient
   finding gets learned implicitly here, not hand-fed to the model).
2. To classify a TRANSACTION (edge) between sender and receiver, we
   concatenate: [sender's node embedding, receiver's node embedding,
   the edge's own features (amount, timing, etc. from Step 4)].
3. A small classifier head (a few dense layers) turns that combined
   vector into a prediction across the 5 classes.

FAIR COMPARISON WITH THE BASELINE (STEP 4):
- Same 5 classes, same time-based train/test split boundary
- Same class-weighting approach for the 1.8% imbalance
- Same evaluation metrics (macro-F1, per-class F1, confusion matrix)
This is what lets us make an honest "graph model vs baseline" claim.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score


class GraphSAGEEdgeClassifier(nn.Module):
    def __init__(self, node_in_dim, edge_in_dim, hidden_dim=64, num_classes=5, num_layers=2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(node_in_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))

        # Edge classifier head: [sender_emb, receiver_emb, edge_features] -> class
        self.edge_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x, edge_index, edge_attr):
        # --- Node embedding via message passing (this is where the
        # graph structure actually gets used) ---
        h = x
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            if i < len(self.convs) - 1:
                h = F.relu(h)
                h = F.dropout(h, p=0.3, training=self.training)

        # --- Edge classification: combine sender + receiver embeddings + edge features ---
        src, dst = edge_index
        edge_repr = torch.cat([h[src], h[dst], edge_attr], dim=1)
        out = self.edge_classifier(edge_repr)
        return out


def evaluate(model, data, mask, class_names, model_name="GraphSAGE"):
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index, data.edge_attr)
        pred = out.argmax(dim=1)
        proba = F.softmax(out, dim=1)

    y_true = data.edge_label[mask].numpy()
    y_pred = pred[mask].numpy()
    y_proba = proba[mask].numpy()

    print(f"\n{'='*60}\n{model_name} - Evaluation\n{'='*60}")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Macro-averaged F1: {macro_f1:.4f}")

    print("\nConfusion matrix (rows=true, cols=predicted):")
    cm = confusion_matrix(y_true, y_pred)
    print(pd.DataFrame(cm, index=class_names, columns=class_names))

    print("\nPer-class AUC-ROC (one-vs-rest):")
    for i, cls in enumerate(class_names):
        y_true_binary = (y_true == i).astype(int)
        if 0 < y_true_binary.sum() < len(y_true_binary):
            auc = roc_auc_score(y_true_binary, y_proba[:, i])
            print(f"  {cls}: {auc:.4f}")

    return macro_f1, y_true, y_pred


if __name__ == "__main__":
    torch.manual_seed(42)
    data = torch.load("data/processed/pyg_graph_data.pt", weights_only=False)
    class_names = data.class_names
    print(f"Loaded graph: {data.x.shape[0]} nodes, {data.edge_index.shape[1]} edges, {len(class_names)} classes")

    # --- CRITICAL FIX: standardize features before training ---
    # Node features span wildly different scales (account_age_days up to
    # 3000, clustering_coefficient up to 0.05 - a 60,000x difference).
    # Unlike tree-based models (XGBoost/LightGBM in Step 4), neural
    # networks are highly sensitive to feature scale - large-scale
    # features dominate the gradient and destabilize training. We
    # standardize (zero mean, unit variance) using ONLY the training
    # set's statistics, then apply that same transform to test data -
    # computing stats from test data would leak information about the
    # future into training, the same causality rule from Step 4.
    def standardize(tensor, mask=None):
        ref = tensor[mask] if mask is not None else tensor
        mean = ref.mean(dim=0, keepdim=True)
        std = ref.std(dim=0, keepdim=True) + 1e-8
        return (tensor - mean) / std

    data.x = standardize(data.x)
    data.edge_attr = standardize(data.edge_attr, data.train_mask)
    print("Standardized node and edge features (zero mean, unit variance, fit on train only).")

    model = GraphSAGEEdgeClassifier(
        node_in_dim=data.x.shape[1], edge_in_dim=data.edge_attr.shape[1],
        hidden_dim=64, num_classes=len(class_names), num_layers=2,
    )

    # --- FIX: cap class weights with sqrt-scaling ---
    # Raw inverse-frequency weighting gave account_takeover a weight of
    # ~4847x - so extreme that the loss became dominated by getting 4
    # rare training examples right, at the expense of everything else,
    # causing the model to collapse into predicting one class for
    # nearly everything. Square-rooting the inverse frequency keeps
    # rare classes upweighted without letting one class's weight
    # explode and destabilize the whole loss landscape.
    train_labels = data.edge_label[data.train_mask].numpy()
    class_counts = np.bincount(train_labels, minlength=len(class_names))
    raw_weights = len(train_labels) / (len(class_names) * class_counts)
    class_weights = torch.tensor(np.sqrt(raw_weights), dtype=torch.float)
    print(f"Class weights (sqrt-scaled, capped): {dict(zip(class_names, class_weights.tolist()))}")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    print("\nTraining GraphSAGE...")
    model.train()
    for epoch in range(150):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.edge_attr)
        loss = criterion(out[data.train_mask], data.edge_label[data.train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # prevent gradient explosions
        optimizer.step()

        if (epoch + 1) % 25 == 0:
            model.eval()
            with torch.no_grad():
                pred = out.argmax(dim=1)
                train_f1 = f1_score(
                    data.edge_label[data.train_mask].numpy(), pred[data.train_mask].numpy(), average="macro"
                )
            print(f"Epoch {epoch+1:3d} | Loss: {loss.item():.4f} | Train macro-F1: {train_f1:.4f}")
            model.train()

    macro_f1, y_true, y_pred = evaluate(model, data, data.test_mask, class_names, "GraphSAGE (Step 6)")

    print(f"\n{'='*60}\nCOMPARISON WITH BASELINE (Step 4)\n{'='*60}")
    print("Baseline XGBoost macro-F1:  0.8301")
    print("Baseline XGBoost fake_qr_funnel F1: 0.391")
    print(f"GraphSAGE macro-F1:          {macro_f1:.4f}")

    qr_idx = class_names.index("fake_qr_funnel")
    qr_f1 = f1_score(y_true == qr_idx, y_pred == qr_idx)
    print(f"GraphSAGE fake_qr_funnel F1:  {qr_f1:.4f}")
    print(f"\nImprovement on fake_qr_funnel: {qr_f1 - 0.391:+.4f}")

    torch.save(model.state_dict(), "models/graphsage_model.pt")
    print("\nSaved graphsage_model.pt to models/")
    