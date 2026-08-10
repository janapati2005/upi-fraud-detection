# UPI Fraud Detection — Graph Neural Networks for Indian Digital Payment Fraud

A multi-class fraud detection system for UPI/digital payments that combines engineered synthetic data (grounded in real documented Indian fraud cases) with real labeled fraud data, and compares a tabular baseline (XGBoost/LightGBM) against a graph neural network (GraphSAGE) to test whether relational structure meaningfully improves fraud detection.

**Core result:** the graph model improved overall macro-F1 from 0.830 to 0.880, with its largest gain (+0.177 F1) landing specifically on the one fraud typology that depends on relationships between accounts rather than individual transaction attributes — the exact case a graph model is supposed to help with.

---

## Table of contents

1. [Why this project exists](#why-this-project-exists)
2. [Project structure](#project-structure)
3. [Setup](#setup)
4. [How to reproduce every step](#how-to-reproduce-every-step)
5. [Methodology, step by step](#methodology-step-by-step)
6. [Results](#results)
7. [Known limitations](#known-limitations)
8. [Future improvements](#future-improvements)
9. [Glossary](#glossary)

---

## Why this project exists

Most public fraud datasets (like [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), the closest public proxy to UPI transaction data) are realistic in transaction amounts and balances, but structurally too "flat" for graph-based fraud detection — accounts barely repeat, and there's no device/IP information connecting accounts to each other. This project:

1. **Proves that gap empirically** (not just assumes it) by analyzing PaySim directly.
2. **Builds a synthetic dataset that fills it** — with real relational structure (device sharing, repeated behavior, fraud rings), grounded in three documented Indian fraud typologies (refund fraud rings, mule account networks, fake QR funnels), plus a fourth typology (account takeover) extracted directly from PaySim's real labeled fraud.
3. **Deliberately builds in the scammer's evasion tactics** — every fraud pattern has a proven legitimate look-alike (e.g., a person hitting a bank transaction limit looks like smurfing; a family sharing a phone looks like a device ring), so the model has to learn genuine distinguishing signal instead of shortcuts.
4. **Benchmarks a graph model against a tabular baseline honestly** — same features where possible, same time-based train/test split, same evaluation metrics — to make a defensible claim about when and why graph structure helps.

---

## Project structure

```
upi-fraud-detection/
├── data/
│   ├── raw/                          # PaySim CSV goes here (not committed - see Setup)
│   └── processed/                    # All generated datasets (not committed - regenerate via scripts)
├── src/
│   ├── generate_legit_traffic.py     # Step 2a: background legit transactions
│   ├── inject_fraud_rings.py         # Step 2b: 4 fraud patterns + compound + sleeper mules, orchestrates full dataset build
│   ├── generate_hard_negatives.py    # Step 2c: 5 legitimate look-alike patterns
│   ├── add_account_takeover_typology.py  # Step 2d: real fraud extracted from PaySim
│   ├── feature_engineering.py        # Step 4a: causal per-transaction features
│   ├── train_baseline_model.py       # Step 4b: XGBoost/LightGBM baseline
│   ├── build_graph.py                # Step 5a: NetworkX graph + structural validation
│   ├── build_pyg_dataset.py          # Step 5b: PyTorch Geometric tensor conversion
│   ├── train_graphsage_model.py      # Step 6: GraphSAGE training + evaluation
│   └── evaluate_full.py              # Step 7: account-level rollup + real-world PaySim validation
├── models/                           # Trained model weights (not committed - regenerate via scripts)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

Download [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) (`PS_20174392719_1491204439457_log.csv`) and place it in `data/raw/`. This is used in two places: Step 1 (empirical analysis, not scripted — see Methodology) and Step 2d/7 (real fraud extraction and real-world validation).

---

## How to reproduce every step

Run in this exact order — each script depends on outputs from the previous one:

```bash
python src/generate_legit_traffic.py       # -> data/processed/accounts.csv, legit_transactions.csv
python src/inject_fraud_rings.py           # -> data/processed/final_synthetic_dataset.csv
python src/feature_engineering.py          # -> data/processed/features_dataset.csv
python src/train_baseline_model.py         # -> models/baseline_xgboost.pkl, baseline_lightgbm.pkl
python src/build_graph.py                  # -> data/processed/node_graph_features.csv
python src/build_pyg_dataset.py            # -> data/processed/pyg_graph_data.pt
python src/train_graphsage_model.py        # -> models/graphsage_model.pt
python src/evaluate_full.py                # -> final evaluation, account rollup, real-world validation
```

Each script prints its own verification checks and fails loudly (via `assert` statements) if something is inconsistent — the pipeline is self-verifying, not just self-reporting.

---

## Methodology, step by step

### Step 1 — Understanding real fraud data first (analysis, not scripted)

Before writing any generation code, PaySim was loaded and analyzed directly. Two findings shaped the entire project:

1. **PaySim lacks relational structure.** Only 9,298 accounts (out of 6.36 million transactions) ever appear as a sender more than once; the most active sender appears only 3 times. No `device_id`, no IP — nothing connects separate accounts as controlled by the same operator. This is the evidence-based reason a custom synthetic layer was built rather than using PaySim alone.
2. **PaySim's `isFraud` label represents exactly one narrow fraud mechanism**: account takeover (TRANSFER then CASH_OUT to drain a hijacked account before it can be frozen). `isFlaggedFraud` is a separate business rule (flags transfers over ₹200,000), not a second fraud type.

### Step 2 — Building the synthetic dataset

**2a. Background legitimate traffic** (`generate_legit_traffic.py`): 20,000 accounts (log-normal age distribution, 90% unique devices / 10% realistic device-sharing clusters, bank distribution weighted to match real mule-account concentration data) and 200,000 ordinary transactions (P2P/merchant/bill-pay split, realistic amount distributions per type).

**2b. Fraud injection** (`inject_fraud_rings.py`): four structural patterns mapped to three real-world typologies:

| Structural pattern | Mechanism | Real typology |
|---|---|---|
| Smurfing | Large sum split into 20-60 small transactions to many receivers | `refund_fraud_ring` |
| Mule chain | Money moves through 3-5 accounts fast, each skimming a cut | `mule_account_network` |
| Fan-in funnel | Many accounts feed one collector, which cashes out fast | `mule_account_network` |
| Device ring | Multiple accounts share one device ID, transact densely internally | `fake_qr_funnel` |

Also includes **compound fraud** (`inject_layered_mule_network`) — 25 rings combining fan-in collection + chain layering + cashout in one operation, mirroring the real placement→layering→integration laundering model — and **sleeper mule accounts** (`inject_sleeper_mule_chain`) — mule roles drawn from a measured bottom-10th-percentile activity pool, simulating rings that recruit aged-but-quiet accounts to evade "new account" heuristics.

**2c. Hard negatives** (`generate_hard_negatives.py`): every fraud pattern above has a proven legitimate look-alike, so the model can't learn shortcuts:

| Fraud pattern | Legitimate look-alike | Real-world basis | Proven numerical gap |
|---|---|---|---|
| Smurfing | Repeated payment to one receiver | UPI apps cap single transactions (₹25k-1L); a large legit payment must be split | 38 receivers/sender (fraud) vs. 1 (legit) |
| Mule chain | Family chain transfer | Money passed through family members for a real reason (school fees, etc.) | 15 min/hop (fraud) vs. 37.7 hr/hop (legit) |
| Fan-in funnel | Recurring merchant | A real shopkeeper collects from customers, pays a supplier — daily, indefinitely | 1 active day (fraud) vs. 56.4 active days (legit) |
| Device ring | Shared-device-external | Families share one phone for UPI, but pay outside people, not each other | 83% internal transfers (fraud) vs. 0% (legit) |
| Sleeper mule | Dormant reactivation | A genuinely low-activity account makes one real, one-time large payment | Distinguished by chain continuation, not activity level alone |

**2d. Real fraud typology** (`add_account_takeover_typology.py`): rather than inventing a 4th synthetic pattern, 150 real, labeled fraud transactions were extracted directly from PaySim (its TRANSFER→CASH_OUT account-takeover pattern). Account metadata (device, bank, age) is necessarily synthetic-filled since PaySim doesn't provide it — the transaction behavior itself is real.

**Final dataset**: 207,863 transactions, 1.815% fraud rate, 4 real fraud typologies, 5 hard-negative patterns, all verified via automated assertions (no label leakage, no timestamp overrun, fraud/legit pairs are numerically distinguishable).

### Step 3 — Deciding what to do with PaySim's real legitimate data

Decision: **do not merge** PaySim's legitimate transactions into the training set (they lack device/bank/history fields, same gap identified in Step 1). Instead, reserved as a held-out real-world validation set for Step 7.

### Step 4 — Tabular baseline model

**4a. Feature engineering** (`feature_engineering.py`): 17 features per transaction, all **causal** (computed using only information available before that transaction — no future-peeking), each one tied to a signal proven to matter in Step 2's hard-negative audit (e.g., `distinct_receivers_last_10` directly encodes the smurfing-vs-legit-repeated-payment signal).

**4b. Model training** (`train_baseline_model.py`): multi-class from the start (5 classes: legit + 4 typologies, no binary-first compromise), time-based train/test split (train on earliest 70%, test on most recent 30% — never a random split, to avoid leaking future information), class weights (not SMOTE) to handle the 1.8% imbalance without adding synthetic-on-synthetic noise. XGBoost and LightGBM both trained and compared.

### Step 5 — Building the graph

**5a. NetworkX construction + validation** (`build_graph.py`): built the transaction graph (20,300 nodes, 207,863 edges) and empirically confirmed device ring accounts show ~6-7x higher clustering coefficient than both ordinary accounts and their legitimate look-alike — proof the graph has real structural signal to learn from, before any model touched it.

**5b. PyTorch Geometric conversion** (`build_pyg_dataset.py`): converted to the tensor format required for GNN training — node feature matrix (account age + graph structural features), edge index, edge features (reused from Step 4), and edge labels, with the same time-based train/test split boundary as the baseline for a fair comparison. Framing decision: classify **transactions (edges)**, not accounts (nodes) — directly comparable to the baseline; account-level risk is derived afterward (Step 7), not modeled separately.

### Step 6 — GraphSAGE training

**Architecture** (`train_graphsage_model.py`): GraphSAGE (not plain GCN) was chosen specifically because it learns a general aggregation function rather than memorizing a fixed graph — critical since the time-based split means some test-time transactions involve accounts with limited training-time history, and this same inductive property was later reused in Step 7 for real-world PaySim validation.

**A real debugging story worth noting**: the first training run collapsed (0.095 macro-F1, predicting one class for 98% of transactions). Root cause: unnormalized features spanning wildly different scales (`account_age_days` 0-3000 vs `clustering_coefficient` 0-0.05, a 60,000x difference) combined with an extreme class weight (4,847x for the rarest class). Fixed via feature standardization (fit on training data only) and sqrt-scaled class weight capping. This is a known GNN failure mode that tree-based models don't share, since trees are scale-invariant.

### Step 7 — Full evaluation

**Account-level rollup**: transaction-level predictions aggregated to per-account risk view (total transactions, flagged count, flagged percentage) — mirrors how a real fraud team would act (freeze/investigate an account based on a pattern of flags, not one isolated prediction).

**Real-world validation against held-out PaySim data**: leveraging GraphSAGE's inductive design, the trained model (no retraining) was run on 5,000 real legitimate PaySim transactions and 2,000 real fraud PaySim transactions, none used during training, on accounts that don't exist in the training graph at all.

---

## Results

### Baseline vs. graph model

| Metric | XGBoost (baseline) | GraphSAGE | Change |
|---|---|---|---|
| Overall macro-F1 | 0.830 | **0.880** | +0.050 |
| `fake_qr_funnel` (device ring) F1 | 0.391 | **0.568** | **+0.177** |
| `mule_account_network` F1 | 0.813 | 0.909 | +0.096 |
| `refund_fraud_ring` F1 | 0.961 | 0.929 | -0.032 |
| `account_takeover` F1 | 0.988 | 1.000 | +0.012 |

The graph model's largest improvement landed specifically on the one fraud typology that depends on account relationships (shared device, dense internal transfers) rather than individual transaction attributes — exactly the case a row-by-row tabular model is structurally unable to see, and exactly what Step 5's clustering-coefficient analysis predicted in advance.

### Real-world validation (held-out PaySim, never seen during training)

- **False positive rate on 5,000 real legitimate transactions: 0%**
- **Recall on 2,000 real fraud transactions from accounts with no training-graph history: 0%**

Both numbers together reveal a **cold-start limitation** (see below) rather than genuine discrimination — this was deliberately tested (not just the flattering false-positive number reported alone) to get an honest picture.

---

## Known limitations

Stated directly, because a fraud system that claims perfect coverage is a red flag, not a strength:

1. **Cold-start problem**: the model performs strongly on accounts with established history in the trained graph, but degrades significantly on brand-new, never-seen accounts — most of its strongest signals (prior transaction count, time-since-last-transaction, graph clustering) don't exist yet for a new account. This mirrors a well-known real-world fraud detection challenge. A production system would need a fallback rule-based layer for new accounts until they accumulate enough history.
2. **Adaptive/threshold-gaming scammers**: the model hasn't been tested against an adversarial round where a simulated scammer tries to stay under learned detection thresholds.
3. **Seasonal legitimate spikes**: transaction bursts during festivals/wedding season aren't modeled as legitimate context.
4. **Single legit look-alike per fraud pattern**: each fraud pattern has one proven legitimate counterpart; real life likely has 2-3 plausible innocent explanations for each shape.
5. **Four typologies, not exhaustive**: refund fraud rings, mule networks, fake QR funnels, and account takeover are real and documented, but don't cover every UPI fraud mechanism (e.g., synthetic identity fraud, card-not-present analogs).

---

## Future improvements

- Fallback rule-based scoring for cold-start accounts, blended with the graph model as accounts accumulate history
- Adversarial training round to test/harden against threshold-gaming behavior
- Seasonal/contextual features to reduce false positives during known legitimate spike periods
- SHAP-based explainability layer for per-prediction interpretability
- Additional legitimate look-alikes per fraud pattern
- Latency/inference-time benchmarking for production feasibility

---

## Glossary

- **DataFrame** — pandas table structure; rows and columns you query with code.
- **Causal feature** — a feature computed using only information available before the event being predicted, to avoid leaking future information.
- **Log-normal distribution** — produces mostly small/medium values with a long tail of larger ones; realistic for account age, income, transaction size.
- **Data leakage** — when information revealing the label accidentally ends up in a feature the model shouldn't have access to.
- **Hard negative** — a legitimate example deliberately included because it structurally resembles a fraud pattern, forcing the model to learn real signal instead of a shortcut.
- **Macro-F1** — F1 score averaged equally across all classes, regardless of class size; prevents a model from hiding poor rare-class performance behind a large majority class.
- **Node / Edge** — in graph terms, a node is an entity (account); an edge is a connection (transaction).
- **Clustering coefficient** — measures whether a node's neighbors are also connected to each other; high values indicate a dense, unusual cluster.
- **GraphSAGE** — a graph neural network architecture that learns a general neighbor-aggregation function rather than memorizing a fixed graph, enabling inference on previously unseen nodes.
- **Inductive vs. transductive** — inductive models generalize to new, unseen nodes; transductive models require the full graph (including test nodes) to be present during training.
- **Cold-start problem** — the difficulty of judging an entity (here, an account) that has little to no prior history for a model to learn from.
