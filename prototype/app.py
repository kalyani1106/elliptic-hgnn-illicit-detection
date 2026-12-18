r"""
Streamlit Presentation Prototype:
Heterogeneous Graph Neural Network for Illicit Cryptocurrency Transaction Detection

Run locally using the existing project virtual environment:
  .\hgnn_env\Scripts\python.exe -m streamlit run prototype\app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from architecture_diagrams import (
    generate_model_architecture_diagram,
    generate_system_pipeline_diagram,
)
from data_loader import (
    EXPERIMENT_SPECS,
    RESULTS_DIR,
    STAGE4_DIR,
    load_causal_and_benchmark_tracks,
    load_dataset_overview,
    load_multiseed_status,
    load_stage4_seed42_results,
    load_validation_transaction_catalog,
)
from inference import run_live_validation_inference

PROTO_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PROTO_DIR / "assets"

st.set_page_config(
    page_title="HGNN Illicit Crypto Detection",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.main-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: #1A202C;
    margin-bottom: 0.15rem;
}
.subtitle {
    font-size: 0.98rem;
    color: #4A5568;
    margin-bottom: 1.0rem;
}
.badge-verified {
    display: inline-block;
    background-color: #E6FFFA;
    color: #234E52;
    border: 1px solid #81E6D9;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}
.badge-pending {
    display: inline-block;
    background-color: #FEFCBF;
    color: #744210;
    border: 1px solid #F6E05E;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}
.badge-demo {
    display: inline-block;
    background-color: #FED7D7;
    color: #742A2A;
    border: 1px solid #FC8181;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_cached_dataset_overview() -> dict:
    return load_dataset_overview()


@st.cache_data(show_spinner=False)
def get_cached_stage4():
    return load_stage4_seed42_results()


@st.cache_data(show_spinner=False)
def get_cached_tracks():
    return load_causal_and_benchmark_tracks()


@st.cache_data(show_spinner=False)
def get_cached_val_catalog() -> pd.DataFrame:
    return load_validation_transaction_catalog("E2")


def ensure_diagrams() -> tuple[Path, Path]:
    sys_img = ASSETS_DIR / "system_pipeline_diagram.png"
    mod_img = ASSETS_DIR / "model_comparison_diagram.png"
    if not sys_img.exists():
        generate_system_pipeline_diagram(sys_img)
    if not mod_img.exists():
        generate_model_architecture_diagram(mod_img)
    return sys_img, mod_img


# ----------------------------------------------------------------------
# Sidebar Navigation
# ----------------------------------------------------------------------
st.sidebar.title("HGNN AML Prototype")
st.sidebar.caption("IV-Year B.Tech | Batch-8 | Strictly Causal Track")

NAV_SECTIONS = [
    "A. Project Overview",
    "B. System Architecture",
    "C. Dataset Explorer",
    "D. Model Architecture",
    "E. Model Performance",
    "F. Interactive Prediction Demo",
    "G. Explainability",
]
section = st.sidebar.radio("Navigation", NAV_SECTIONS)

st.sidebar.divider()
st.sidebar.markdown(
    "**Protocol Guarantees**\n"
    "- Train: Steps `1–29` (`26,381` labeled)\n"
    "- Val: Steps `30–39` (`8,999` labeled)\n"
    "- Test: Steps `40–49` (`11,184` labeled)\n"
    "- Target `out_degree == 0`\n"
    "- No raw 55 wallet horizon features\n"
    "- No `Aggregate_feature_1–72`"
)

ds_overview = get_cached_dataset_overview()
comp_df, metrics_by_exp, history_by_exp = get_cached_stage4()
sys_img_path, mod_img_path = ensure_diagrams()


# ======================================================================
# A. PROJECT OVERVIEW
# ======================================================================
if section == "A. Project Overview":
    st.markdown('<div class="main-title">Heterogeneous Graph Neural Network for Illicit Cryptocurrency Transaction Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Causal Temporal-Frequency Heterogeneous Graph Learning over Elliptic++ (Strict Pre-Step Evaluation)</div>', unsafe_allow_html=True)
    st.markdown('<span class="badge-verified">Verified Artifacts & Saved Checkpoints</span> &nbsp; <span class="badge-pending">Multi-Seed E1/E2/E4 Runs In Progress</span>', unsafe_allow_html=True)

    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{ds_overview['total_transactions']:,}", "49 Discrete Time Steps")
    c2.metric("Unique Wallets", f"{ds_overview['unique_wallets']:,}", "27 Causal Features (t_prev < t)")
    c3.metric("Baseline E0 Val PR-AUC", "0.9291", "F1 = 0.8862 (Steps 30–39)")
    c4.metric("Best Stage 4 E2 Val PR-AUC", "0.9408", "+0.0117 PR-AUC | F1 = 0.9013")

    st.divider()
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Problem Statement & Motivation")
        st.write(
            "Cryptocurrency networks enable pseudonymous, high-velocity fund transfers across ransomware, "
            "scams, darknet markets, and money-laundering rings. While tabular classifiers examine transactions "
            "in isolation and homogeneous transaction-flow GNNs miss address reuse patterns, standard graph "
            "benchmarks also suffer from severe temporal leakage:"
        )
        st.markdown(
            "- **Wallet Horizon Leakage:** Raw Elliptic++ `wallets_features.csv` (55 features) remain constant "
            "across time steps and encode future block appearances (`steps 1–49`).\n"
            "- **Descendant Feature Leakage:** `Aggregate_feature_1–72` and `out_txs_degree` incorporate future "
            "spending behavior within the same time step.\n"
            "- **Cumulative Snapshot Leakage:** Bidirectional message passing across multi-step snapshots leaks "
            "contemporaneous and future peer context."
        )
    with col_r:
        st.subheader("Proposed Strictly Causal HGNN Solution")
        st.write(
            "We enforce a **Strict Pre-Step Arrival Prediction Protocol** alongside a **Causal Temporal-Frequency "
            "Heterogeneous GNN (`CausalTempFreqHGNN`)**:"
        )
        st.markdown(
            "1. **27-Dim Causal Wallet History (`t_prev < t`):** Point-in-time cumulative counts, active spans, "
            "and transaction-level BTC/fee summaries; unseen wallets receive exact `0.0` vectors.\n"
            "2. **Target-Isolated HeteroGraph (`out_degree == 0`):** Arriving target transactions at step `t` "
            "receive strictly historical wallet messages (`<= t`) and never update wallets or peer targets.\n"
            "3. **Temporal-Frequency Fusion:** Combines raw `Local_feature_1..93` projections, level-2 Haar / "
            "basis-aligned adaptive transforms, and causal relative-lag `Time2Vec` (`log1p(step - t_tx)`) via "
            "per-node normalized softmax gating."
        )

    st.info(
        "**Research Scope Note:** Stage 4 Seed-42 ablations (`E0–E4`) and `E0` multi-seed (`42, 43, 44`) are complete "
        "on Validation (`steps 30–39`). Multi-seed runs for `E1`, `E2`, and `E4` (`seeds 43, 44`) are tracked dynamically "
        "in **E. Model Performance** and clearly marked when pending."
    )


# ======================================================================
# B. SYSTEM ARCHITECTURE
# ======================================================================
elif section == "B. System Architecture":
    st.markdown('<div class="main-title">System Pipeline & Strictly Causal Graph Construction</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">End-to-end flow from Elliptic++ raw CSVs to target-isolated pre-step illicit prediction</div>', unsafe_allow_html=True)

    st.image(str(sys_img_path), width="stretch", caption="Figure 1: Strictly Causal Pre-Step HGNN Pipeline and Heterogeneous Relation Constraints")

    st.subheader("Heterogeneous Nodes & Temporal Edge Filtering Rules at Step t")
    rel_df = pd.DataFrame([
        {
            "Source Node": "transaction",
            "Relation": "transaction_flow",
            "Target Node": "transaction",
            "Temporal Constraint": "src_time < t AND dst_time < t",
            "Targets Update?": "No (Historical Tx <-> Tx only)",
        },
        {
            "Source Node": "transaction",
            "Relation": "rev_transaction_flow",
            "Target Node": "transaction",
            "Temporal Constraint": "src_time < t AND dst_time < t",
            "Targets Update?": "No (Historical Tx <-> Tx only)",
        },
        {
            "Source Node": "transaction",
            "Relation": "outputs_to",
            "Target Node": "wallet",
            "Temporal Constraint": "tx_time < t strictly",
            "Targets Update?": "Blocked (Targets NEVER update wallets)",
        },
        {
            "Source Node": "transaction",
            "Relation": "rev_inputs_to",
            "Target Node": "wallet",
            "Temporal Constraint": "tx_time < t strictly",
            "Targets Update?": "Blocked (Targets NEVER update wallets)",
        },
        {
            "Source Node": "wallet",
            "Relation": "inputs_to",
            "Target Node": "transaction",
            "Temporal Constraint": "tx_time <= t",
            "Targets Update?": "Target Txs RECEIVE historical wallet context",
        },
        {
            "Source Node": "wallet",
            "Relation": "rev_outputs_to",
            "Target Node": "transaction",
            "Temporal Constraint": "tx_time <= t",
            "Targets Update?": "Target Txs RECEIVE historical wallet context",
        },
    ])
    st.dataframe(rel_df, width="stretch", hide_index=True)

    st.success(
        "**Verified Stage 2 Invariant:** Across representative steps `[2, 10, 29, 30, 39, 49]`, target transaction "
        "`out_degree == 0`, 1-hop/2-hop target reachability = `0`, peer target perturbation delta = `0.0e+00`, "
        "and peer target feature gradients = `0.0e+00`."
    )


# ======================================================================
# C. DATASET EXPLORER
# ======================================================================
elif section == "C. Dataset Explorer":
    st.markdown('<div class="main-title">Elliptic++ Dataset Explorer & Temporal Shift Diagnostics</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Empirical node, edge, label, and distribution-shift statistics across steps 1–49</div>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Transactions", f"{ds_overview['total_transactions']:,}")
    c2.metric("Known Labeled", f"{ds_overview['total_known']:,}", f"Illicit={ds_overview['total_illicit']:,} (9.76%)")
    c3.metric("Unique Wallets", f"{ds_overview['unique_wallets']:,}")
    c4.metric("Tx-Flow Edges", f"{ds_overview['tx_flow_edges']:,}")
    c5.metric("Wallet-Tx Edges", f"{ds_overview['addr_tx_edges'] + ds_overview['tx_addr_edges']:,}", "AddrTx + TxAddr")

    st.subheader("Chronological Split Summary (Disjoint Time Horizons)")
    st.dataframe(ds_overview["split_summary_df"], width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    shift_df = ds_overview["step_shift_df"]

    with col_a:
        fig_cls = px.bar(
            x=["Illicit (Class 1)", "Licit (Class 2)", "Unknown (Class 3)"],
            y=[ds_overview["total_illicit"], ds_overview["total_licit"], ds_overview["total_unknown"]],
            color=["Illicit", "Licit", "Unknown"],
            color_discrete_map={"Illicit": "#C53030", "Licit": "#2B6CB0", "Unknown": "#A0AEC0"},
            labels={"x": "Transaction Class", "y": "Count"},
            title="Transaction Class Distribution (N = 203,769)",
        )
        fig_cls.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_cls, width="stretch")

    with col_b:
        fig_step = px.bar(
            shift_df,
            x="step",
            y=["n_illicit", "n_licit"],
            color_discrete_map={"n_illicit": "#C53030", "n_licit": "#3182CE"},
            labels={"step": "Time Step", "value": "Known Labeled Transactions", "variable": "Class"},
            title="Known Transaction Counts by Time Step (Steps 1–49)",
        )
        fig_step.add_vrect(x0=29.5, x1=39.5, fillcolor="green", opacity=0.08, line_width=0, annotation_text="Val (30–39)")
        fig_step.add_vrect(x0=39.5, x1=49.5, fillcolor="red", opacity=0.07, line_width=0, annotation_text="Test (40–49)")
        fig_step.update_layout(height=380)
        st.plotly_chart(fig_step, width="stretch")

    col_c, col_d = st.columns(2)
    with col_c:
        fig_shift = px.line(
            shift_df,
            x="step",
            y="local93_centroid_l2_shift",
            markers=True,
            color="split",
            labels={"step": "Time Step", "local93_centroid_l2_shift": "L2 Centroid Distance vs Train Mean"},
            title="Local_1–93 Feature Centroid Shift (Step 43 Spike = 4.05)",
        )
        fig_shift.add_vline(x=43, line_dash="dash", line_color="red", annotation_text="Step 43 Shift")
        fig_shift.update_layout(height=380)
        st.plotly_chart(fig_shift, width="stretch")

    with col_d:
        b_counts = ds_overview["wallet_meta"]["boundary_counts"]
        b_df = pd.DataFrame([
            {
                "Step": int(k),
                "With Prior History (< t)": v["wallets_with_prior_history"],
                "Unseen Before Step": v["wallets_without_prior_history"],
            }
            for k, v in sorted(b_counts.items(), key=lambda kv: int(kv[0]))
        ])
        fig_w = px.bar(
            b_df,
            x=b_df["Step"].astype(str),
            y=["With Prior History (< t)", "Unseen Before Step"],
            title="Global Wallet Causal History Coverage at Boundary Steps",
            labels={"x": "Prediction Step t", "value": "Wallet Count", "variable": "State"},
            color_discrete_map={"With Prior History (< t)": "#2C7A7B", "Unseen Before Step": "#CBD5E0"},
        )
        fig_w.update_layout(height=380)
        st.plotly_chart(fig_w, width="stretch")

    with st.expander("Excluded Leakage Sources & Causal Wallet Feature Schema (27 Dimensions)"):
        st.write("**Excluded sources:**", ds_overview["wallet_meta"]["excluded_sources"])
        st.write("**Attribution assumption:**", ds_overview["wallet_meta"]["attribution_assumption"])
        st.write("**27 Causal wallet columns:**", ", ".join(ds_overview["wallet_meta"]["feature_columns"]))


# ======================================================================
# D. MODEL ARCHITECTURE
# ======================================================================
elif section == "D. Model Architecture":
    st.markdown('<div class="main-title">Baseline vs. Causal Temporal-Frequency HGNN Architecture</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Modular extensions over AdaptiveRelationHGNN preserving identical backbone depth and causal constraints</div>', unsafe_allow_html=True)

    st.image(str(mod_img_path), width="stretch", caption="Figure 2: Side-by-side Architecture of Baseline AdaptiveRelationHGNN (E0) and Proposed CausalTempFreqHGNN (E1–E4)")

    st.subheader("Component Comparison Across Controlled Variants (h = 64, l = 2)")
    arch_df = pd.DataFrame([
        {
            "Exp": "E0",
            "Architecture": "AdaptiveRelationHGNN (Baseline)",
            "Tx Raw Branch": "93 -> 64",
            "Module A (Feature/Freq)": "None",
            "Module B (Temporal)": "None",
            "Module C (Fusion Gate)": "None",
            "Wallet Encoder": "27 -> 64",
            "Params": "95,179",
        },
        {
            "Exp": "E1",
            "Architecture": "CausalTempFreqHGNN (none + Time2Vec)",
            "Tx Raw Branch": "93 -> 64",
            "Module A (Feature/Freq)": "None",
            "Module B (Temporal)": "log1p(lag) -> Time2Vec(8) -> 64",
            "Module C (Fusion Gate)": "2-way LayerNorm Softmax",
            "Wallet Encoder": "27 -> 64",
            "Params": "96,541",
        },
        {
            "Exp": "E2",
            "Architecture": "CausalTempFreqHGNN (Fixed Haar + Time2Vec)",
            "Tx Raw Branch": "93 -> 64",
            "Module A (Feature/Freq)": "Fixed Level-2 Haar (93->95->64)",
            "Module B (Temporal)": "log1p(lag) -> Time2Vec(8) -> 64",
            "Module C (Fusion Gate)": "3-way LayerNorm Softmax",
            "Wallet Encoder": "27 -> 64",
            "Params": "103,262",
        },
        {
            "Exp": "E3",
            "Architecture": "CausalTempFreqHGNN (Adaptive MLP + Time2Vec)",
            "Tx Raw Branch": "93 -> 64",
            "Module A (Feature/Freq)": "Basis Align MLP (use_fft=False)",
            "Module B (Temporal)": "log1p(lag) -> Time2Vec(8) -> 64",
            "Module C (Fusion Gate)": "3-way LayerNorm Softmax",
            "Wallet Encoder": "27 -> 64",
            "Params": "107,422",
        },
        {
            "Exp": "E4",
            "Architecture": "CausalTempFreqHGNN (Adaptive FFT + Time2Vec)",
            "Tx Raw Branch": "93 -> 64",
            "Module A (Feature/Freq)": "Basis Align + rfft/irfft (2 bands)",
            "Module B (Temporal)": "log1p(lag) -> Time2Vec(8) -> 64",
            "Module C (Fusion Gate)": "3-way LayerNorm Softmax",
            "Wallet Encoder": "27 -> 64",
            "Params": "111,650",
        },
    ])
    st.dataframe(arch_df, width="stretch", hide_index=True)

    st.warning(
        "**Methodological Caution on FFT:** In **E4**, `torch.fft.rfft/irfft` operates across learned latent channels (`64` dims). "
        "Because Elliptic `Local_feature_1..93` are anonymized tabular features rather than physical waveforms, we treat the FFT branch strictly "
        "as an empirical representation hypothesis—and Stage 4 Seed-42 results show **E2 (Fixed Haar)** outperformed **E4** on Validation PR-AUC (`0.9408` vs `0.9389`)."
    )


# ======================================================================
# E. MODEL PERFORMANCE
# ======================================================================
elif section == "E. Model Performance":
    st.markdown('<div class="main-title">Experimental Performance & Ablation Comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Strictly separating Seed-42 validation ablations, completed vs pending multi-seed runs, and held-out test / legacy tracks</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs([
        "Stage 4 Seed-42 Ablations (Val 30–39)",
        "Multi-Seed Status (42, 43, 44)",
        "Causal Test (40–49) & Legacy Benchmark Tracks",
    ])

    with tab1:
        st.markdown('<span class="badge-verified">All 5 Experiments Complete (Seed 42, Validation Steps 30–39)</span>', unsafe_allow_html=True)
        disp_comp = comp_df.copy()
        for c in ["Val_PR_AUC", "Val_ROC_AUC", "Val_Precision", "Val_Recall", "Val_F1"]:
            disp_comp[c] = disp_comp[c].round(4)
        st.dataframe(disp_comp, width="stretch", hide_index=True)

        c_left, c_right = st.columns([1.4, 1.0])
        with c_left:
            metric_choice = st.selectbox("Convergence Metric", ["val_pr_auc", "val_roc_auc", "val_loss", "train_loss"])
            fig_conv = go.Figure()
            for exp_key, hdf in history_by_exp.items():
                fig_conv.add_trace(go.Scatter(
                    x=hdf["epoch"],
                    y=hdf[metric_choice],
                    mode="lines",
                    name=EXPERIMENT_SPECS[exp_key]["short_name"],
                ))
            fig_conv.update_layout(
                title=f"Convergence Curve ({metric_choice}) — Seed 42",
                xaxis_title="Epoch",
                yaxis_title=metric_choice,
                height=420,
                legend=dict(orientation="h", yanchor="bottom", y=-0.35),
            )
            st.plotly_chart(fig_conv, width="stretch")

        with c_right:
            cm_exp = st.selectbox("Inspect Confusion Matrix (Validation 30–39)", list(EXPERIMENT_SPECS.keys()), index=2)
            cm = np.array(metrics_by_exp[cm_exp]["confusion_matrix"])
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Pred Licit", "Pred Illicit"],
                y=["True Licit", "True Illicit"],
                color_continuous_scale="Blues",
                title=f"{cm_exp} Val Confusion Matrix (Thr={metrics_by_exp[cm_exp]['threshold']:.2f})",
            )
            fig_cm.update_layout(height=420)
            st.plotly_chart(fig_cm, width="stretch")

        st.subheader("Per-Step Validation PR-AUC (Steps 30–39)")
        step_rows = []
        for exp_key, m in metrics_by_exp.items():
            for rec in m["validation_per_step"]:
                step_rows.append({
                    "Experiment": exp_key,
                    "Step": rec["step"],
                    "PR-AUC": rec["PR-AUC"],
                    "F1": rec["F1"],
                    "Illicit": rec["n_illicit"],
                })
        step_df = pd.DataFrame(step_rows)
        fig_s = px.line(step_df, x="Step", y="PR-AUC", color="Experiment", markers=True, height=360)
        st.plotly_chart(fig_s, width="stretch")

    with tab2:
        runs_df, agg_df = load_multiseed_status()
        st.markdown('<span class="badge-pending">Live Disk Status — Only Finished `metrics.json` Runs Reported as Complete</span>', unsafe_allow_html=True)
        st.write("")
        st.subheader("Multi-Seed Aggregated Summary (Mean ± Sample Std)")
        st.dataframe(agg_df, width="stretch", hide_index=True)

        st.subheader("Per-Run Multi-Seed Registry (E0, E1, E2, E4 × Seeds 42, 43, 44)")
        st.dataframe(runs_df, width="stretch", hide_index=True)

    with tab3:
        causal_res, bench_df = get_cached_tracks()
        st.warning(
            "**Strict Protocol Separation:** Causal Track results (pre-step target-isolated graphs, 27 causal wallet features, `local_only` 93 tx features) "
            "and Historical Benchmark Track results (cumulative snapshots, 55 horizon-leaked wallet features, `Aggregate_feature_1–72`) must NEVER be "
            "compared as equivalent evaluation protocols."
        )
        if causal_res is not None:
            st.subheader("Saved Causal Baseline E0 Out-of-Time Test Evaluation (Steps 40–49)")
            tp = causal_res["test_pooled"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Test Pooled PR-AUC", f"{tp['PR-AUC']:.4f}")
            k2.metric("Test Pooled ROC-AUC", f"{tp['ROC-AUC']:.4f}")
            k3.metric("Test Pooled F1 (Thr=0.63)", f"{tp['F1']:.4f}", f"Prec={tp['Precision']:.4f} | Rec={tp['Recall']:.4f}")
            k4.metric("Steps 40–42 vs 43–49 PR-AUC", "0.8514 vs 0.0263", "Step 43 shift collapse (F1=0.0000)")

            t_df = pd.DataFrame(causal_res["test_per_step"])[["step", "n_total", "n_illicit", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1"]]
            st.dataframe(t_df, width="stretch", hide_index=True)

        st.subheader("Legacy Non-Causal Benchmark Track (Preserved Historical Reference Only)")
        st.dataframe(bench_df, width="stretch", hide_index=True)


# ======================================================================
# F. INTERACTIVE PREDICTION DEMONSTRATION
# ======================================================================
elif section == "F. Interactive Prediction Demo":
    st.markdown('<div class="main-title">Interactive Causal Transaction Prediction Demonstration</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Real `torch.no_grad()` forward inference using verified Stage 4 checkpoints on Validation Steps 30–39 (no retraining, test 40–49 untouched)</div>', unsafe_allow_html=True)

    catalog = get_cached_val_catalog()

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        exp_choice = st.selectbox(
            "Select Verified Model Checkpoint",
            list(EXPERIMENT_SPECS.keys()),
            index=2,
            format_func=lambda k: EXPERIMENT_SPECS[k]["short_name"],
        )
    with col_cfg2:
        step_choice = st.selectbox("Select Validation Step", sorted(catalog["time_step"].unique().tolist()), index=2)
    with col_cfg3:
        cls_filter = st.selectbox("Filter Transactions by True Label", ["All", "Illicit", "Licit"])

    sub_cat = catalog[catalog["time_step"] == int(step_choice)]
    if cls_filter != "All":
        sub_cat = sub_cat[sub_cat["true_label"] == cls_filter]

    sub_cat = sub_cat.sort_values(["true_label", "saved_val_prob"], ascending=[True, False]).reset_index(drop=True)

    tx_input_col1, tx_input_col2 = st.columns([2, 1])
    with tx_input_col1:
        selected_tx_id = st.selectbox(
            f"Select Transaction from Step {step_choice} ({len(sub_cat)} matching)",
            sub_cat["tx_id"].tolist(),
            format_func=lambda tid: f"txId {tid} | True={sub_cat.loc[sub_cat['tx_id']==tid, 'true_label'].iloc[0]}",
        )
    with tx_input_col2:
        manual_tx_id = st.text_input("Or Enter Validation txId Directly", value="")

    target_tx_id = manual_tx_id.strip() if manual_tx_id.strip() else selected_tx_id
    match_row = catalog[catalog["tx_id"] == target_tx_id]

    if len(match_row) == 0:
        st.error(f"txId `{target_tx_id}` was not found in the validation set (steps 30–39). Test transactions (steps 40–49) are restricted.")
    else:
        row_info = match_row.iloc[0]
        if st.button("Run Live Checkpoint Inference", type="primary"):
            with st.spinner(f"Loading cached causal_step_{int(row_info['time_step']):02d}.pt and running {exp_choice} forward pass..."):
                res = run_live_validation_inference(
                    exp_key=exp_choice,
                    tx_id=str(row_info["tx_id"]),
                    global_tx_idx=int(row_info["global_tx_idx"]),
                    step=int(row_info["time_step"]),
                )
            st.session_state["last_prediction"] = res

    if "last_prediction" in st.session_state:
        res = st.session_state["last_prediction"]
        if res["mode"] == "REAL_CHECKPOINT_INFERENCE":
            st.markdown('<span class="badge-verified">LIVE CHECKPOINT INFERENCE (Verified Validation Snapshot)</span>', unsafe_allow_html=True)
            st.write("")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Class", res["predicted_class"], f"Threshold = {res['threshold']:.2f}")
            m2.metric("Illicit Probability", f"{res['probability_illicit']:.4f}", f"Logit = {res['logit']:.3f}")
            m3.metric("True Label", res["true_class"], "Correct" if res["correct"] else "Misclassified")
            m4.metric("Graph Snapshot Scale", f"{res['n_graph_tx']:,} txs", f"{res['n_graph_wallets']:,} wallets")

            c_feat, c_wal = st.columns(2)
            with c_feat:
                st.subheader("Transaction Features")
                if res["raw_ledger_summary"] is not None:
                    r = res["raw_ledger_summary"]
                    raw_tbl = pd.DataFrame([
                        {"Attribute": k, "Value": f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k])}
                        for k in ["txId", "Time step", "in_txs_degree", "total_BTC", "fees", "size", "num_input_addresses", "num_output_addresses", "in_BTC_total", "out_BTC_total"]
                    ])
                    st.dataframe(raw_tbl, width="stretch", hide_index=True)
                st.caption(f"Normalized Local_1–93 L2 norm = {res['norm_local93_l2']:.3f}; first 8 normalized values: {np.round(res['norm_local93_preview'][:8], 3).tolist()}")

            with c_wal:
                st.subheader(f"Strictly Causal Wallet Context ({res['num_connected_wallets']} linked wallets)")
                if len(res["wallet_context_df"]) > 0:
                    st.dataframe(res["wallet_context_df"], width="stretch", hide_index=True)
                else:
                    st.info("No incident wallets found in AddrTx/TxAddr for this transaction.")

            if res["node_gate_weights"] is not None:
                st.subheader("Transaction-Specific Modality Gate Weights")
                gw_df = pd.DataFrame([
                    {"Modality Branch": k, "Softmax Weight": v}
                    for k, v in res["node_gate_weights"].items()
                ])
                fig_gw = px.bar(gw_df, x="Modality Branch", y="Softmax Weight", color="Modality Branch", range_y=[0, 1], height=280)
                st.plotly_chart(fig_gw, width="stretch")

            with st.expander("Inference Workflow Explanation"):
                st.markdown(
                    f"1. Loaded pre-step causal snapshot `causal_step_{res['time_step']:02d}.pt` containing transactions `time <= {res['time_step']}`.\n"
                    f"2. Encoded target transaction `txId={res['tx_id']}` at `lag = {res['time_step']} - {res['time_step']} = 0` alongside historical transactions (`lag >= 1`).\n"
                    f"3. Aggregated strictly historical (`t_prev < {res['time_step']}`) 27-dim wallet features via `inputs_to` and `rev_outputs_to` (`target out_degree == 0`).\n"
                    f"4. Computed logit `{res['logit']:.4f}` -> sigmoid `{res['probability_illicit']:.4f}` vs validation-selected threshold `{res['threshold']:.2f}`."
                )
        else:
            st.markdown('<span class="badge-demo">ILLUSTRATIVE DEMO MODE (Fallback Only)</span>', unsafe_allow_html=True)
            st.warning(f"Live checkpoint inference unavailable: {res['reason']}")


# ======================================================================
# G. EXPLAINABILITY
# ======================================================================
elif section == "G. Explainability":
    st.markdown('<div class="main-title">Model-Level vs. Transaction-Specific Explainability</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Global learned relation/modality parameters vs per-transaction gating and causal neighborhood context</div>', unsafe_allow_html=True)

    st.info(
        "**Distinction:** `AdaptiveRelationConv` softmax weights and validation-step mean modality weights reflect **model-level global reliance** "
        "learned across training steps `1–29`. Transaction-specific explainability requires inspecting an individual transaction's **per-node modality gate vector** "
        "and **1-hop causal wallet attributes** (produced when you run a prediction in Section F)."
    )

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.subheader("Model-Level: Validation Mean Modality Gate Weights (Step 39)")
        mod_rows = []
        for exp_key in ["E1", "E2", "E3", "E4"]:
            mw = metrics_by_exp[exp_key].get("modality_weights_val_step39") or {}
            for branch, val in mw.items():
                mod_rows.append({"Experiment": exp_key, "Branch": branch, "Mean Softmax Weight": val})
        mod_df = pd.DataFrame(mod_rows)
        fig_m = px.bar(
            mod_df,
            x="Experiment",
            y="Mean Softmax Weight",
            color="Branch",
            barmode="stack",
            title="Learned Modality Allocation Across Ablations",
            height=380,
        )
        st.plotly_chart(fig_m, width="stretch")

    with col_g2:
        st.subheader("Model-Level: AdaptiveRelationConv Relation Weights")
        rel_exp = st.selectbox("Select Model for Relation Weights", list(EXPERIMENT_SPECS.keys()), index=2)
        rw = metrics_by_exp[rel_exp]["relation_weights"]
        rw_rows = []
        for layer_name, dst_dict in rw.items():
            for dst_t, rel_map in dst_dict.items():
                for rk, rv in rel_map.items():
                    rw_rows.append({"Layer": layer_name, "Target": dst_t, "Relation": rk, "Softmax Weight": rv})
        rw_df = pd.DataFrame(rw_rows)
        fig_r = px.bar(
            rw_df,
            x="Relation",
            y="Softmax Weight",
            color="Layer",
            barmode="group",
            title=f"{rel_exp} Relation Weights (Near-Uniform ~0.25 / ~0.50)",
            height=380,
        )
        st.plotly_chart(fig_r, width="stretch")

    st.subheader("Transaction-Specific Explanation (From Latest Section F Inference)")
    if "last_prediction" in st.session_state and st.session_state["last_prediction"]["mode"] == "REAL_CHECKPOINT_INFERENCE":
        lp = st.session_state["last_prediction"]
        st.write(
            f"Showing transaction-specific context for **`txId = {lp['tx_id']}`** (Model `{lp['experiment']}`, Step `{lp['time_step']}`, "
            f"Predicted **`{lp['predicted_class']}`** with `P(Illicit) = {lp['probability_illicit']:.4f}`):"
        )
        if lp["node_gate_weights"] is not None:
            st.write("**Node-specific modality gate weights:**", {k: round(v, 4) for k, v in lp["node_gate_weights"].items()})
        else:
            st.write("Baseline `E0` has no modality gate (raw-only transaction encoder).")
        if len(lp["wallet_context_df"]) > 0:
            st.dataframe(lp["wallet_context_df"], width="stretch", hide_index=True)
    else:
        st.caption("Run a prediction in **F. Interactive Prediction Demo** to populate transaction-specific gate weights and causal wallet history here.")
