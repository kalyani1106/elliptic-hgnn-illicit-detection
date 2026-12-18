# VIGNAN'S INSTITUTE OF INFORMATION TECHNOLOGY (AUTONOMOUS)
**IV-Year Sec: -C; Batch-8** | **Project Guide:** Mrs. Y. Jayalakshmi

| Sl No | Name | Reg. No. | Signature |
| :---: | :--- | :--- | :--- |
| 1 | Rowthu Kalyani | 23L31A12F0 | |
| 2 | Sakalabattula Srivalli | 23L31A12F3 | |
| 3 | Tatori Sarvani | 23L31A12G6 | |
| 4 | Senapathi Rahul | 23L31A12F7 | |
| 5 | Polisetti Siva Shankar Ajay | 23L31A12D1 | |

## Project Title
**Causal Temporal-Frequency Heterogeneous Graph Neural Network for Illicit Cryptocurrency Transaction Detection** *(Word count: 11)*

**Abstract** *(Word count: 178)*: Detecting illicit activity on Bitcoin transaction networks is critical for anti-money laundering (AML), yet existing graph benchmarks frequently suffer from temporal data leakage via static full-horizon wallet statistics, descendant-contaminated aggregate features, and non-causal transductive splits. This project develops a strictly causal Heterogeneous Graph Neural Network (HGNN) over the Elliptic++ dataset (203,769 transactions and 822,942 wallets across 49 discrete time steps). Using only intrinsic Local_feature_1–93 transaction attributes and 27 newly engineered point-in-time wallet behavioral features aggregated strictly prior to each prediction step (t_prev < t), we construct pre-step target-isolated heterogeneous graphs where arriving target transactions maintain zero out-degree. Extending the AdaptiveRelationHGNN baseline (E0), we introduce CausalTempFreqHGNN incorporating a causal relative-lag Time2Vec encoder, feature transformations (fixed level-2 Haar wavelet, adaptive MLP, and basis-aligned FFT), and per-node normalized softmax gating trained with Binary Focal Loss on chronological steps 1–29. On validation steps 30–39, E2 (Fixed Haar + Time2Vec + 3-way Gate) improves PR-AUC from 0.9291 (E0) to 0.9408 and F1 from 0.8862 to 0.9013, while multi-seed evaluations for E1, E2, and E4 remain in progress alongside a locally deployable Streamlit prototype.

**Keywords** *(5 terms)*: Illicit Cryptocurrency Detection; Heterogeneous Graph Neural Networks; Temporal-Frequency Learning; Causal Graph Evaluation; Elliptic++ Dataset

## 1. Introduction *(Word count: 110)*
Cryptocurrency blockchains record pseudonymous value transfers whose rapid cross-address layering challenges conventional rule-based anti-money laundering (AML) monitoring. While tabular classifiers evaluate transactions in isolation and homogeneous transaction-flow Graph Neural Networks (GNNs) overlook wallet-sharing behavior, prior Elliptic++ graph pipelines often incorporate non-causal hindsight information—including full-horizon wallet summaries, within-step descendant aggregate features, and bidirectional future-window message passing. Because operational AML triage must score incoming transactions strictly from pre-arrival evidence without seeing future peer transfers, realistic evaluation requires strict temporal isolation. This project implements a point-in-time causal HGNN framework integrating historical wallet context, relative-lag temporal encodings, and multi-scale feature transformations to deliver leak-free, interpretable illicit transaction risk scoring alongside an interactive presentation prototype.

## 2. Literature Review *(Word count: 123)*
Weber et al. [1] introduced the Elliptic Bitcoin transaction graph and benchmarked Random Forest, Graph Convolutional Networks (GCN), and EvolveGCN, while Elmougy and Liu [2] expanded the dataset to Elliptic++ with 822,942 wallet nodes and bipartite incidence links. Foundational inductive and heterogeneous architectures—including GraphSAGE [4], R-GCN [6], HAN [7], HGT [8], TGAT [10], and TransformerConv [11]—demonstrated strong neighborhood aggregation over typed graphs, supported by Focal Loss [13] and decoupled AdamW optimization [15] for imbalanced detection. Recently, Lin et al. [16] proposed ChronoWave-GNN combining level-2 Haar Discrete Wavelet Transforms, sinusoidal time encodings, and normalization-aware fusion over TransformerConv on Elliptic. However, ChronoWave-GNN evaluates a stratified 80/10/10 split with non-reproducible architectural specifications, and standard Elliptic++ features embed full-horizon leakage, motivating our strictly causal heterogeneous temporal-frequency formulation.

## 3. Research Gap
- Full-horizon & descendant leakage in raw Elliptic++ (`wallets_features.csv` 55 invariant columns, `Aggregate_feature_1–72`, `out_txs_degree`, cumulative snapshots `G_39`/`G_49`).
- Non-causal `stratified 80/10/10` evaluation, missing architectural specifications, and dataset count mismatch (`45,576` vs `46,564`) in ChronoWave-GNN (2026).
- Inability of unweighted cumulative wallet aggregates to separate recent bursts from stale history under strict causality.
- Unverified fixed Haar vs. learnable spectral/MLP transformations over anonymized tabular features.

## 4. Research Objectives
1. Engineer 27 strictly causal wallet features (`t_prev < t`).
2. Enforce pre-step target-isolated heterogeneous graphs (`out_degree = 0`).
3. Extend `AdaptiveRelationHGNN` (`E0`) modularly into `CausalTempFreqHGNN` (`E1–E4`).
4. Conduct controlled ablations (`E0–E4`), empirical leakage proofs, and deploy a Streamlit prototype.

## 5. Methodology
- Chronological split: Train `1–29` (`26,381`), Val `30–39` (`8,999`), Test `40–49` (`11,184`).
- `Local_feature_1–93` normalized on training steps `1–29`; `27` causal wallet features normalized on `7,555,817` observed states (`2–29`).
- Target-isolated graph `G_causal(t)`, `CausalTempFreqHGNN` (`Module A/B/C` + `AdaptiveRelationConv`), Stage 2 causal isolation (`0.0` diff & peer grad), Stage 3 seed-42 `0.0` parity.

![System Pipeline](assets/system_pipeline_diagram.png)
![Model Architecture Comparison](assets/model_comparison_diagram.png)

## 6. Results and Discussions
- **Application (App):** Seven-section Streamlit prototype (`prototype/app.py`) on `hgnn_env`.
- **Dashboard:** Interactive Plotly charts, confusion matrices, convergence curves, and live multi-seed tracker.
- **Input:** Pre-step cached validation snapshots (`causal_step_30..39.pt`) and transaction selection (`assets/prototype_input_preview.png`).
- **Processing:** Read-only `torch.no_grad()` inference with `best_model.pt` checkpoints and 1-hop historical wallet context.
- **Output:** Seed-42 Val (`30–39`) PR-AUC: `E0=0.9291`, `E1=0.9375`, `E2=0.9408`, `E3=0.9370`, `E4=0.9389`; `E0` 3-seed mean `0.9317 ± 0.0044`; `E1/E2/E4` seeds `43–44` pending; `E0` causal test (`40–49`) `PR-AUC=0.5993` with Step 43 shift collapse.

![Stage 4 Convergence Curves](assets/stage4_convergence_curves.png)
![Stage 4 Metrics Comparison](assets/stage4_ablation_metrics_comparison.png)
![Live Prototype Output](assets/prototype_output_preview.png)
![Step 43 Shift Diagnostics](assets/step43_distribution_shift_diagnostics.png)

## 7. Conclusions *(Word count: 114)*
This project established a strictly verified causal pre-step evaluation framework for illicit Bitcoin transaction detection on Elliptic++, eliminating full-horizon wallet leakage, descendant aggregate contamination, and target-to-target message passing. Controlled Seed-42 ablations on validation steps 30–39 show that adding causal relative-lag Time2Vec (E1) and fixed level-2 Haar wavelet gating (E2) raises PR-AUC from 0.9291 to 0.9408 and F1 from 0.8862 to 0.9013 within a 3.8 GB CPU RAM envelope. Key limitations include severe Step 43–49 distribution-shift recall collapse on held-out causal test baseline E0, lack of sub-step ordering, and pending multi-seed runs for E1, E2, and E4. Future work comprises completing multi-seed runs, held-out test evaluation, probability calibration under concept drift, and timestamped wallet-to-wallet edges.

## 8. References *(17 IEEE citations)*
[1] M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson, and C. E. Leiserson, "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics," in Proc. KDD Workshop on Anomaly Detection in Finance, 2019, arXiv:1908.02591.
[2] Y. Elmougy and L. Liu, "Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics," in Proc. 29th ACM SIGKDD Conf. Knowl. Discov. Data Min. (KDD '23), Long Beach, CA, USA, Aug. 2023, doi: 10.1145/3580305.3599803.
[3] T. N. Kipf and M. Welling, "Semi-Supervised Classification with Graph Convolutional Networks," in Proc. 5th Int. Conf. Learn. Represent. (ICLR), 2017.
[4] W. L. Hamilton, R. Ying, and J. Leskovec, "Inductive Representation Learning on Large Graphs," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, pp. 1024–1034, 2017.
[5] P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, "Graph Attention Networks," in Proc. 6th Int. Conf. Learn. Represent. (ICLR), 2018.
[6] M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov, and M. Welling, "Modeling Relational Data with Graph Convolutional Networks," in The Semantic Web (ESWC 2018), LNCS vol. 10843, pp. 593–607, Springer, 2018, doi: 10.1007/978-3-319-93417-4_38.
[7] X. Wang, H. Ji, C. Shi, B. Wang, Y. Ye, P. Cui, and P. S. Yu, "Heterogeneous Graph Attention Network," in Proc. World Wide Web Conf. (WWW '19), pp. 2022–2032, 2019, doi: 10.1145/3308558.3313562.
[8] Z. Hu, Y. Dong, K. Wang, and Y. Sun, "Heterogeneous Graph Transformer," in Proc. Web Conf. (WWW '20), pp. 2704–2710, 2020, doi: 10.1145/3366423.3380027.
[9] A. Pareja, G. Domeniconi, J. Chen, T. Ma, T. Suzumura, H. Kanezashi, T. Kaler, T. B. Schardl, and C. E. Leiserson, "EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs," in Proc. AAAI Conf. Artif. Intell., vol. 34, no. 04, pp. 5363–5370, 2020, doi: 10.1609/aaai.v34i04.5984.
[10] D. Xu, C. Ruan, E. Korpeoglu, S. Kumar, and K. Achan, "Inductive Representation Learning on Temporal Graphs," in Proc. Int. Conf. Learn. Represent. (ICLR), 2020.
[11] Y. Shi, Z. Huang, S. Feng, H. Zhong, W. Wang, and Y. Sun, "Masked Label Prediction: Unified Message Passing Model for Semi-Supervised Classification," in Proc. 30th Int. Joint Conf. Artif. Intell. (IJCAI-21), 2021.
[12] S. M. Kazemi, R. Goel, S. Eghbali, J. Ramanan, J. Sahota, S. Thakur, S. Wu, C. Smyth, P. Poupart, and M. A. Brubaker, "Time2Vec: Learning a Vector Representation of Time," arXiv:1907.05321, Jul. 2019.
[13] T.-Y. Lin, P. Goyal, R. B. Girshick, K. He, and P. Dollár, "Focal Loss for Dense Object Detection," in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), pp. 2980–2988, 2017.
[14] M. Fey and J. E. Lenssen, "Fast Graph Representation Learning with PyTorch Geometric," in ICLR Workshop on Representation Learning on Graphs and Manifolds, 2019, arXiv:1903.02428.
[15] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in Proc. 7th Int. Conf. Learn. Represent. (ICLR), 2019.
[16] Z. Lin, Q. Luo, D. Wu, J. Shen, L. Li, X. Nong, and Z. Qin, "Detecting illicit transactions in bitcoin: a wavelet-temporal graph transformer approach for anti-money laundering," Scientific Reports, vol. 16, art. 1548, Jan. 2026, doi: 10.1038/s41598-025-23901-3.
[17] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD '16), pp. 785–794, 2016.