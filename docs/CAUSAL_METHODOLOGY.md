# Methodology Documentation: Strictly Causal Heterogeneous Graph Neural Network for Illicit Cryptocurrency Detection

This document specifies the leakage audit, causal feature engineering, target-isolated per-step heterogeneous graph construction, verification tests, model training, evaluation protocol, and empirical findings for the **Strict Pre-Step Causal Track**, distinguishing it clearly from the **Standard Elliptic++ Benchmark Track**.

---

## 1. Elliptic++ Dataset & Temporal Leakage Audit

### 1.1 Dataset Overview & Split Boundaries
- **Transactions:** `203,769` total transactions across `49` discrete time steps (`1–49`), with `4,545` illicit (`class = 1`), `42,019` licit (`class = 2`), and `157,205` unknown (`class = 3`) nodes.
- **Chronological Split (strictly disjoint):**
  - **Training (`steps 1–29`):** `26,381` known-label transactions (`2,871` illicit, `23,510` licit; `10.88%` illicit).
  - **Validation (`steps 30–39`):** `8,999` known-label transactions (`1,038` illicit, `7,961` licit; `11.53%` illicit).
  - **Test (`steps 40–49`):** `11,184` known-label transactions (`636` illicit, `10,548` licit; `5.69%` illicit).
- **Wallets & Bipartite Incidence:** `822,942` unique wallet addresses (`920,691` unique `(address, Time step)` pairs after deduplication), linked via `477,117` input-to-transaction edges (`AddrTx_edgelist.csv`) and `837,124` transaction-to-output edges (`TxAddr_edgelist.csv`), plus `234,355` directed transaction-flow edges (`txs_edgelist.csv`). All `2,868,964` raw / `2,775,637` deduplicated wallet-to-wallet edges (`AddrAddr_edgelist.csv`) lack timestamps and are excluded from all temporal experiments.

### 1.2 Empirical Leakage Audit Findings
A systematic read-only audit of raw files (`data/raw/`), preprocessing scripts, and cumulative snapshots (`G_29`, `G_39`, `G_49`) identified three distinct leakage or hindsight pathways in the standard Elliptic++ representation:

1. **Original 55 Wallet Features Encode Full-Horizon (`Steps 1–49`) Lifetime Summaries (*Confirmed Leakage*):**
   - Across all `61,487` multi-step wallets (`97,749` inter-step transitions in `wallets_features.csv`), **all 55 feature columns have zero (`0`) value changes across time steps**. For example, wallet rows labeled `Time step = 25` (`<= 29`) already contain `last_block_appeared_in = 485,959` (Step 48), and Step 01 rows already contain `last_block_appeared_in` up to `487,975` (Step 49) and `num_timesteps_appeared_in` up to `47`.
   - Although only `15,663 / 474,120` (`3.30%`) of train-period wallets continue into steps `30–49`, they are high-degree hubs touching **`11,671 / 26,381` (`44.24%`)** of labeled training transactions and `2,574 / 8,999` (`28.60%`) of labeled validation transactions (touching wallets active in `40–49`).

2. **Precomputed `Aggregate_feature_1–72` and `out_txs_degree` Encode Descendant Behavior (*Confirmed Within-Step Descendant Leakage*):**
   - All `234,355` edges in `txs_edgelist.csv` have `source_time == target_time` (`0` cross-step edges). However, `Aggregate_feature_1–72` aggregate both incoming parent and outgoing child transaction neighbors within the step (e.g., on the `55,322` `only_out` transactions with zero incoming edges, `Aggregate_feature_69` correlates `|r| = 0.8577` with outgoing child `Local_feature_14` mean), and `out_txs_degree` (`> 0` for `73.87%` train / `73.62%` val / `75.41%` test txs) counts future spending child transactions.
   - Moreover, `Aggregate_feature_8` (`r = 0.9944`), `Aggregate_feature_10` (`r = 0.9926`), and `Aggregate_feature_7` (`r = 0.9824`) correlate strongly with `Time step`, driving severe out-of-time distribution shift when included in GNNs.

3. **Cumulative Multi-Step Window Evaluation (`G_39`, `G_49`) Introduces Contemporaneous & Future-Window Message Passing (*Potential Leakage Relative to Online Prediction*):**
   - Inside cumulative snapshots `G_39` and `G_49`, **`31.00%` (`2,790 / 8,999`)** of validation transactions and **`33.07%` (`3,698 / 11,184`)** of test transactions connect to wallets that execute later transactions within `[30, 39]` / `[40, 49]`, enabling `tx(t_later) -> wallet -> tx(t_earlier)` paths, while bidirectional `tx_flow` (`rev_transaction_flow` / `to_undirected`) propagates within-step child signals.

To isolate genuine predictive generalization from hindsight contamination, we constructed a separate **Strict Pre-Step Causal Track** while preserving all existing benchmark artifacts unchanged.

---

## 2. Strictly Causal Point-in-Time Wallet Features (`27` Dimensions)

Implemented in [build_causal_wallet_features.py](file:///d:/Final%20Year%20Project/HGNN_Crypto_Detection/src/build_causal_wallet_features.py) and stored in `data/processed/causal_dataset/`.

### 2.1 Explicit Source & Attribution Assumptions
- **Excluded completely:** `wallets_features.csv` (all 55 original columns), `wallets_classes.csv`, `txs_classes.csv`, `Aggregate_feature_1–72`, `out_txs_degree`, and absolute block/step numbers.
- **Permitted raw inputs:** Only historical transactions with `t_prev < t_pred` using intrinsic ledger fields from `txs_features.csv` (`txId`, `Time step`, `total_BTC`, `fees`, `size`, `num_input_addresses`, `num_output_addresses`, `in_BTC_total`, `out_BTC_total`), joined to `AddrTx_edgelist.csv` (sender role) and `TxAddr_edgelist.csv` (receiver role).
- **Missing-attribute audit:** Out of `203,769` transactions, `965` rows have missing `other` ledger attributes, and **`0` `AddrTx` or `TxAddr` edges are incident to those `965` transactions**. Thus every historical wallet-linked transaction has 100% complete ledger attributes.
- **Transaction-Level BTC Association Disclaimer (Non-Conservation):** Because `AddrTx_edgelist.csv` and `TxAddr_edgelist.csv` are unweighted `(address, txId)` edge lists without per-UTXO address split values, BTC and fee statistics reflect **transaction-level amounts associated with participating wallets, not per-wallet BTC attribution**. A transaction's full BTC amount may be associated with multiple participating wallets; therefore, summed wallet aggregates are **not network-conserving balances**.

### 2.2 Exact 27-Feature Schema (`CAUSAL_WALLET_DIM = 27`)
For wallet $w$ at prediction step $t$, over deduplicated historical transactions $T_{<t}(w) = E^{\text{in}}_{<t}(w) \cup E^{\text{out}}_{<t}(w)$ with strictly earlier time steps $t_u < t$:

| Index | Feature Name | Formula / Definition ($t_u < t$) | Scaling |
| :---: | :--- | :--- | :--- |
| `0` | `has_prior_history` | `1.0` if $\|T_{<t}(w)\| > 0$, else `0.0` | Unscaled (`0.0`/`1.0`) |
| `1` | `causal_num_txs_total` | $\|T_{<t}(w)\|$ | `log1p` + Z-score |
| `2` | `causal_num_txs_as_sender` | $\|E^{\text{in}}_{<t}(w)\|$ (`AddrTx`) | `log1p` + Z-score |
| `3` | `causal_num_txs_as_receiver` | $\|E^{\text{out}}_{<t}(w)\|$ (`TxAddr`) | `log1p` + Z-score |
| `4` | `causal_num_active_steps` | Count of distinct steps $s < t$ with $w$ active | `log1p` + Z-score |
| `5` | `causal_steps_since_first_seen` | $t - t_{\text{first}}(w)$ (`0` if unseen before $t$) | `log1p` + Z-score |
| `6` | `causal_steps_since_last_seen` | $t - t_{\text{last}}(w)$ (`0` if unseen before $t$) | `log1p` + Z-score |
| `7` | `causal_active_span_steps` | $t_{\text{last}}(w) - t_{\text{first}}(w)$ (`0` if unseen) | `log1p` + Z-score |
| `8–11` | `causal_btc_transacted_{total,min,max,mean}` | Aggregated `total_BTC` over $T_{<t}(w)$ | `log1p` + Z-score |
| `12–15` | `causal_btc_sent_{total,min,max,mean}` | Aggregated `in_BTC_total` over $E^{\text{in}}_{<t}(w)$ (`0` if empty) | `log1p` + Z-score |
| `16–19` | `causal_btc_received_{total,min,max,mean}` | Aggregated `out_BTC_total` over $E^{\text{out}}_{<t}(w)$ (`0` if empty) | `log1p` + Z-score |
| `20–22` | `causal_fees_{total,mean,max}` | Aggregated `fees` over $T_{<t}(w)$ | `log1p` + Z-score |
| `23` | `causal_fee_share_mean` | Mean of $\text{fees}(u) / \max(\text{in\_BTC\_total}(u), 10^{-8})$ over $T_{<t}(w)$ | `log1p` + Z-score |
| `24` | `causal_sender_ratio` | $\|E^{\text{in}}_{<t}(w)\| / \max(\|T_{<t}(w)\|, 1)$ | Linear + Z-score |
| `25` | `causal_mean_tx_size` | Mean of `size` over $T_{<t}(w)$ | `log1p` + Z-score |
| `26` | `causal_mean_tx_io_addrs` | Mean of `num_input_addresses + num_output_addresses` over $T_{<t}(w)$ | `log1p` + Z-score |

### 2.3 Compact Storage & Training-Only Normalization
- Rather than materializing a dense `(49, 822942, 27)` tensor (`~4.35 GB`), cumulative post-step states are stored only at active `(wallet, step)` occurrences (`920,691` rows, `243.39 MB` total on disk) indexed via a strict-past `(49, 822942)` `int32` lookup table `causal_wallet_lookup_before_step.npy` mapping step `t` to each wallet's latest active row with `obs_after_step < t` (`-1` if unseen before `t`).
- `StandardScaler` (`causal_wallet_scaler.joblib`) is fitted via `partial_fit` strictly on **observed wallet states (`has_prior_history == 1`) from training prediction steps `2..29`** (`7,555,817` observed wallet states; zero data from steps `>= 30`). Unseen wallets (`has_prior_history == 0`) remain **exact `0.0` vectors across all 27 dimensions** after normalization.

---

## 3. Transaction Feature Selection (`93` Local Features)

All causal models use exclusively the `local_only` variant (`transaction_features_local_only_normalized.npy`, `93` dimensions):
- `Local_feature_1–93` have `0` missing values across all `203,769` transactions and exclude `Aggregate_feature_1–72` and `out_txs_degree`.
- `SimpleImputer(strategy="median")` and `StandardScaler()` were fitted strictly on training transactions (`Time step <= 29`, `n = 120,804`).
- *(Caveat noted in audit: Elliptic's upstream `Local_feature_1–93` were globally standardized across the raw release by the dataset creators and retain anonymized definitions; exact causal ordering is therefore enforced at the graph, edge, and wallet-aggregation level on top of `local_only`.)*

---

## 4. Strict Pre-Step Prediction Protocol & Target-Isolated Graph

Implemented in [causal_hgnn_data.py](file:///d:/Final%20Year%20Project/HGNN_Crypto_Detection/src/causal_hgnn_data.py). Because Elliptic++ does not provide transaction ordering within a time step, **pre-step arrival prediction** is enforced for every prediction step $t \in \{1, \dots, 49\}$:

- **Node sets in $G_{\text{causal}}(t)$:**
  - Historical transactions (`time_step < t`) + target-step transactions (`time_step == t`). Future transactions (`time_step > t`) are completely absent.
  - Compacted wallet nodes: all wallets incident to transactions with `time_step <= t`, carrying `27`-dim causal features from $t_{\text{prev}} < t$ (zero vectors if appearing for the first time at step $t$).
- **Directed & Reverse Edges in $G_{\text{causal}}(t)$:**
  - `('transaction', 'transaction_flow', 'transaction')` & `rev_transaction_flow`: strictly `tx_time < t` only.
  - `('transaction', 'outputs_to', 'wallet')` & `('transaction', 'rev_inputs_to', 'wallet')`: strictly `tx_time < t` only — **target transactions at step $t$ never update wallet representations**.
  - `('wallet', 'inputs_to', 'transaction')` & `('wallet', 'rev_outputs_to', 'transaction')`: `tx_time <= t` — allows historical and target transactions to receive messages from their associated wallets' strictly historical representations.
- **Target Isolation Invariant:** Every target node ($u$ at `time_step == t`) has **out-degree $= 0$ across all 6 edge types** in $G_{\text{causal}}(t)$. Consequently, no target transaction can send a 1-hop, 2-hop (`target -> wallet -> target`), or $L$-hop message to any contemporaneous peer or wallet node.

---

## 5. Model Architecture, Loss & Training Configuration

- **Architecture:** `AdaptiveRelationHGNN` ([hgnn_model.py](file:///d:/Final%20Year%20Project/HGNN_Crypto_Detection/src/hgnn_model.py)), `95,179` trainable parameters:
  - Type-specific input projections (`93 -> 64` for `transaction`, `27 -> 64` for `wallet`) with `LayerNorm`, `ReLU`, and `Dropout(0.3)`.
  - `2` heterogeneous message-passing layers (`AdaptiveRelationConv`) using relation-specific `SAGEConv(64, 64, aggr="mean")` operators and layer-/target-node-type-specific softmax attention weights (`rel_logits`) applied before summing incoming relation messages, followed by `LayerNorm`, residual skip connection, `ReLU`, and `Dropout(0.3)`. Layer 1 updates `transaction` nodes only.
  - Initial-projection skip concatenation (`[tx_h0 || tx_h2]`, `128` dims) followed by MLP classifier (`128 -> 32 -> 1` raw logit).
- **Loss & Optimization ([train_causal_hgnn.py](file:///d:/Final%20Year%20Project/HGNN_Crypto_Detection/src/train_causal_hgnn.py)):**
  - `BinaryFocalLoss(alpha=0.75, gamma=2.0)` computed solely on `target_known_mask` (`time_step == step` and `binary_y in {0, 1}`). Historical context nodes and unknown (`class == 3`) transactions never contribute supervised loss.
  - One step graph $G_{\text{causal}}(t)$ is loaded and released at a time across training steps `1..29`; gradients are accumulated cleanly and divided by exact training target count (`26,381`) before each `AdamW(lr=1e-3, weight_decay=1e-4)` step (`grad_clip=2.0`, `seed=42`, `epochs=120`, `patience=20`).
  - Early stopping monitors pooled Validation PR-AUC across steps `30–39` (`8,999` targets); classification threshold is selected strictly via Validation F1 over `[0.10, 0.99]` (`step 0.01`).

---

## 6. Verification, Perturbation Tests, Caching & Reproducibility

1. **Causal Wallet Verification ([verify_causal_wallet_features.py](file:///d:/Final%20Year%20Project/HGNN_Crypto_Detection/src/verify_causal_wallet_features.py)):**
   - Validated `27`-feature schema, unscaled `has_prior_history`, and exact `0.0` vectors for unseen wallets at boundary steps `[1, 2, 29, 30, 39, 40, 49]`.
   - Verified training-only `StandardScaler` parity (`7,555,817` samples, `mean_diff = 0.00e+00`, `var_diff = 0.00e+00`).
   - Verified `12/12` diverse wallets (including dual-role change-address wallets and multi-period wallets) across all `7` boundary steps against brute-force raw CSV calculations (`rtol=1e-5, atol=1e-6`).
   - Passed **future perturbation** (`t > 29`, `t > 39`), **same-step peer perturbation** (`t == 40`), and **target-transaction perturbation** tests with bit-for-bit invariance.
2. **Per-Step Causal Graph Verification ([verify_causal_graph.py](file:///d:/Final%20Year%20Project/HGNN_Crypto_Detection/src/verify_causal_graph.py)):**
   - Verified zero 1-hop/2-hop target reachability across steps `[1, 2, 29, 30, 39, 40..49]`, empty-edge Step 1 execution, compaction equivalence, and split totals (`val=8,999`, `test=11,184`).
   - Empirically proved on Step 40 with `AdaptiveRelationHGNN` that perturbing half the target nodes yields **bit-for-bit identical layer-0 wallet representations**, **bit-for-bit identical unperturbed target logits**, and **`max |grad(peer)| = 0.0e+00`**.
3. **Fingerprinted Disk Cache & Dry-Run Parity:**
   - Cached steps `1–39` on disk (`3.57 GB`, loaded one graph at a time) under a cryptographic `SHA-256` manifest over all `17` source/causal artifacts + config flags (`fingerprint = 83e386a8f22afaf1...`), verifying `39/39` exact tensor equality and stale-cache rejection.
   - 1-epoch dry run + second seed-42 reproducibility pass + standalone [eval_causal_hgnn.py](file:///d:/Final%20Year%20Project/HGNN_Crypto_Detection/src/eval_causal_hgnn.py) confirmed `0.00e+00` max diff across all validation/test probabilities, thresholds, and metrics.

---

## 7. Pooled & Per-Step Evaluation + Benchmark vs. Causal Distinction

**Protocol Boundary Rule:** Benchmark-track and causal-track runs operate under different temporal and feature assumptions and must be reported in separate tables rather than treated as equivalent protocols.

### 7.1 Strict Pre-Step Causal Track Results (`causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120`)
- **Best Epoch:** `114` (`120` epochs run, `train_time = 12,750.75 s`, `test_eval_time = 24.92 s`, `Peak RAM = 3026.92 MB`)
- **Validation Pooled (`30–39`, `n=8,999`, `1,038` illicit):** `PR-AUC = 0.9291`, `ROC-AUC = 0.9768`, `Threshold = 0.63`, `Precision = 0.9425`, `Recall = 0.8362`, `F1 = 0.8862`, `CM = [[7908, 53], [170, 868]]`.
- **Test Pooled (`40–49`, `n=11,184`, `636` illicit):** `PR-AUC = 0.5993`, `ROC-AUC = 0.8376`, `Precision = 0.9072`, `Recall = 0.5377`, `F1 = 0.6752`, `CM = [[10513, 35], [294, 342]]`.
  - **Steps `40–42` (`n=4,497`, `467` illicit):** `PR-AUC = 0.8514`, `ROC-AUC = 0.9373`, `Precision = 0.9716`, `Recall = 0.7323`, `F1 = 0.8352`.
  - **Steps `43–49` (`n=6,687`, `169` illicit):** `PR-AUC = 0.0263`, `ROC-AUC = 0.5688`, `Precision = 0.0000`, `Recall = 0.0000`, `F1 = 0.0000` (`0` TP at threshold `0.63`).
- **Inductive Wallet Slices (Test `40–49`):**
  - `all_unseen_in_train` (`n=8,268`, `633` illicit): `PR-AUC = 0.6038`, `ROC-AUC = 0.7918`, `F1 = 0.6772`.
  - `has_prior_causal_history` (`n=4,604`, `35` illicit): `PR-AUC = 0.0211`, `ROC-AUC = 0.7852`, `F1 = 0.0000`.
  - `no_prior_causal_history` (`n=6,580`, `601` illicit): `PR-AUC = 0.6595`, `ROC-AUC = 0.7865`, `Precision = 0.9293`, `Recall = 0.5691`, `F1 = 0.7059`.

### 7.2 Empirical Step 43–49 Distribution Shift & Recall Collapse
Empirical dataset analysis ([dataset_step_distribution_shift.csv](file:///d:/Final%20Year%20Project/HGNN_Crypto_Detection/results/consolidated/dataset_step_distribution_shift.csv)) shows that at **Step 43**:
- Known illicit count and prevalence drop abruptly from `112–239` (`9.25%–11.10%` in Steps `40–42`) down to `24` (`1.75%` at Step 43) and `2–56` (`0.28%–11.76%` across Steps `43–49`, hitting `0.28%` at Step 46).
- The `Local_feature_1–93` centroid L2 distance from the training (`1–29`) mean spikes from `1.87–2.30` (Steps `40–42`) to **`4.05`** at Step 43 — the single largest step-level feature centroid shift across all `49` time steps.
- Simultaneously, predicted illicit probabilities on illicit transactions shift below the validation-selected threshold (`0.63`), causing **0-TP recall/F1 collapse across Steps `43–49`** — an effect observed consistently across **all** evaluated HGNN models in both the causal track (`F1 = 0.0000`) and the benchmark track (`local_only`, `zerow`, `HeteroSAGE`: `F1 = 0.0000`; `local_plus_other`: `F1 = 0.0103`).

---

## 8. Limitations & Future Work

1. **Upstream `Local_feature_1–93` Standardization & Anonymization:** Elliptic releases `Local_feature_1–93` globally standardized (`mean=0, std=1`) across `1–49` with anonymized semantics; replacing them with raw self-computed ledger features would require direct blockchain node indexing.
2. **Absence of Sub-Step Ordering & Per-Address Output Values:** Elliptic++ omits block-level ordering within a time step and exact per-address BTC amounts in `AddrTx`/`TxAddr`, restricting strict causal history to `t_prev < t` and transaction-level BTC associations.
3. **Static Threshold Fragility Under Severe Concept Drift (Steps 43–49):** A fixed threshold (`0.63`) calibrated on validation (`11.53%` illicit) fails under the abrupt Step 43–49 prevalence and feature shift. Future work should explore **probability calibration / temperature scaling**, **continual/online temporal adaptation** on newly confirmed transactions, and **top-$K$ / alert-budget evaluation** for operational AML triage.
4. **Excluded Untimed Wallet–Wallet Graph:** `AddrAddr_edgelist.csv` (`2.78M` edges) lacks timestamps and remains excluded; reconstructing directed wallet-to-wallet edges with valid `tx_time` provenance from `AddrTx + TxAddr` co-occurrence represents a clean causal extension.
