"""
Read-only artifact and dataset loader for the Streamlit presentation prototype.

Strictly preserves all raw/processed datasets, disk caches, checkpoints, and
ongoing multi-seed training directories without modifying any files outside `prototype/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TEMPORAL_DIR = PROCESSED_DIR / "temporal_dataset"
CAUSAL_DIR = PROCESSED_DIR / "causal_dataset"
STEP_CACHE_DIR = CAUSAL_DIR / "step_graphs_cache"
RESULTS_DIR = ROOT / "results"
STAGE4_DIR = RESULTS_DIR / "stage4_ablation"
MULTISEED_DIR = RESULTS_DIR / "stage4_multiseed"
CONSOLIDATED_DIR = RESULTS_DIR / "consolidated"

EXPERIMENT_SPECS: Dict[str, dict] = {
    "E0": {
        "folder": "E0_baseline",
        "short_name": "E0: Baseline AdaptiveRelationHGNN",
        "model_class": "AdaptiveRelationHGNN",
        "freq_mode": None,
        "use_time_encoder": False,
    },
    "E1": {
        "folder": "E1_raw_time2vec_2way",
        "short_name": "E1: Raw + Time2Vec (2-way Gate)",
        "model_class": "CausalTempFreqHGNN",
        "freq_mode": "none",
        "use_time_encoder": True,
    },
    "E2": {
        "folder": "E2_fixed_haar_time2vec_3way",
        "short_name": "E2: Fixed Haar + Time2Vec (3-way Gate)",
        "model_class": "CausalTempFreqHGNN",
        "freq_mode": "fixed_haar",
        "use_time_encoder": True,
    },
    "E3": {
        "folder": "E3_adaptive_mlp_time2vec_3way",
        "short_name": "E3: Adaptive MLP + Time2Vec (3-way Gate)",
        "model_class": "CausalTempFreqHGNN",
        "freq_mode": "adaptive_mlp",
        "use_time_encoder": True,
    },
    "E4": {
        "folder": "E4_adaptive_fft_time2vec_3way",
        "short_name": "E4: Adaptive FFT + Time2Vec (3-way Gate)",
        "model_class": "CausalTempFreqHGNN",
        "freq_mode": "adaptive_fft",
        "use_time_encoder": True,
    },
}


def load_dataset_overview() -> dict:
    """Return verified dataset counts, split counts, step-shift table, and wallet metadata."""
    shift_df = pd.read_csv(CONSOLIDATED_DIR / "dataset_step_distribution_shift.csv")
    with open(CAUSAL_DIR / "causal_wallet_metadata.json", encoding="utf-8") as f:
        wallet_meta = json.load(f)

    total_tx = int(shift_df["n_all_tx"].sum())
    total_illicit = int(shift_df["n_illicit"].sum())
    total_licit = int(shift_df["n_licit"].sum())
    total_known = int(shift_df["n_known_tx"].sum())
    total_unknown = total_tx - total_known

    split_summary = []
    for split_name, step_label in [("train", "1–29"), ("val", "30–39"), ("test", "40–49")]:
        sub = shift_df[shift_df["split"] == split_name]
        n_all = int(sub["n_all_tx"].sum())
        n_k = int(sub["n_known_tx"].sum())
        n_ill = int(sub["n_illicit"].sum())
        n_lic = int(sub["n_licit"].sum())
        split_summary.append({
            "Split": split_name.capitalize(),
            "Time Steps": step_label,
            "All Transactions": n_all,
            "Known Labeled": n_k,
            "Unknown": n_all - n_k,
            "Illicit": n_ill,
            "Licit": n_lic,
            "Illicit % (Known)": round(100.0 * n_ill / max(n_k, 1), 2),
        })

    return {
        "total_transactions": total_tx,
        "total_illicit": total_illicit,
        "total_licit": total_licit,
        "total_unknown": total_unknown,
        "total_known": total_known,
        "unique_wallets": int(wallet_meta["num_wallets"]),
        "dedup_wallet_obs": int(wallet_meta["num_observed_wallet_step_states"]),
        "tx_flow_edges": 234355,
        "addr_tx_edges": 477117,
        "tx_addr_edges": 837124,
        "addr_addr_raw_excluded": 2868964,
        "step_shift_df": shift_df,
        "split_summary_df": pd.DataFrame(split_summary),
        "wallet_meta": wallet_meta,
    }


def load_stage4_seed42_results() -> Tuple[pd.DataFrame, Dict[str, dict], Dict[str, pd.DataFrame]]:
    """Load Stage 4 Seed-42 comparison table, per-experiment metrics, and training histories."""
    comp_df = pd.read_csv(STAGE4_DIR / "stage4_seed42_comparison.csv")
    metrics_by_exp: Dict[str, dict] = {}
    history_by_exp: Dict[str, pd.DataFrame] = {}

    for exp_key, spec in EXPERIMENT_SPECS.items():
        exp_dir = STAGE4_DIR / spec["folder"]
        with open(exp_dir / "metrics.json", encoding="utf-8") as f:
            metrics_by_exp[exp_key] = json.load(f)
        history_by_exp[exp_key] = pd.read_csv(exp_dir / "history.csv")

    return comp_df, metrics_by_exp, history_by_exp


def load_multiseed_status() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Safely scan `results/stage4_multiseed/` read-only.
    Only treats runs with a completed `metrics.json` as finished; marks in-progress
    or unstarted runs explicitly as Pending / In Progress without touching resume files.
    """
    target_exps = ["E0", "E1", "E2", "E4"]
    seeds = [42, 43, 44]
    records: List[dict] = []

    for exp_key in target_exps:
        folder = EXPERIMENT_SPECS[exp_key]["folder"]
        for seed in seeds:
            if seed == 42:
                exp_dir = STAGE4_DIR / folder
            else:
                exp_dir = MULTISEED_DIR / f"{folder}_seed{seed}"

            m_path = exp_dir / "metrics.json"
            h_path = exp_dir / "history.csv"
            if m_path.exists():
                with open(m_path, encoding="utf-8") as f:
                    m = json.load(f)
                records.append({
                    "Experiment": exp_key,
                    "Label": m["label"],
                    "Seed": seed,
                    "Status": "Completed",
                    "Epochs": f"{m['best_epoch']} / {m['epochs_run']}",
                    "Best_Epoch": int(m["best_epoch"]),
                    "Threshold": round(float(m["threshold"]), 2),
                    "Val_PR_AUC": round(float(m["best_val_pr_auc"]), 4),
                    "Val_ROC_AUC": round(float(m["val_roc_auc"]), 4),
                    "Precision": round(float(m["val_precision"]), 4),
                    "Recall": round(float(m["val_recall"]), 4),
                    "F1": round(float(m["val_f1"]), 4),
                    "Train_Time_s": round(float(m["total_train_duration_s"]), 1),
                    "Peak_RAM_MB": round(float(m["peak_memory_mb"]), 1),
                })
            else:
                ep_done = 0
                if h_path.exists():
                    try:
                        ep_done = int(len(pd.read_csv(h_path)))
                    except Exception:
                        ep_done = 0
                status = f"In Progress ({ep_done}/120 ep)" if ep_done > 0 else "Pending (Not Started)"
                records.append({
                    "Experiment": exp_key,
                    "Label": EXPERIMENT_SPECS[exp_key]["short_name"],
                    "Seed": seed,
                    "Status": status,
                    "Epochs": f"{ep_done} / 120" if ep_done > 0 else "—",
                    "Best_Epoch": None,
                    "Threshold": None,
                    "Val_PR_AUC": None,
                    "Val_ROC_AUC": None,
                    "Precision": None,
                    "Recall": None,
                    "F1": None,
                    "Train_Time_s": None,
                    "Peak_RAM_MB": None,
                })

    runs_df = pd.DataFrame(records)

    # Aggregate only over experiments where ALL 3 seeds are completed (or show completed count)
    agg_rows: List[dict] = []
    for exp_key in target_exps:
        sub = runs_df[(runs_df["Experiment"] == exp_key) & (runs_df["Status"] == "Completed")]
        n_done = len(sub)
        if n_done == 3:
            agg_rows.append({
                "Experiment": exp_key,
                "Completed_Seeds": "3 / 3 (42, 43, 44)",
                "Val_PR_AUC": f"{sub['Val_PR_AUC'].mean():.4f} ± {sub['Val_PR_AUC'].std(ddof=1):.4f}",
                "Val_ROC_AUC": f"{sub['Val_ROC_AUC'].mean():.4f} ± {sub['Val_ROC_AUC'].std(ddof=1):.4f}",
                "Precision": f"{sub['Precision'].mean():.4f} ± {sub['Precision'].std(ddof=1):.4f}",
                "Recall": f"{sub['Recall'].mean():.4f} ± {sub['Recall'].std(ddof=1):.4f}",
                "F1": f"{sub['F1'].mean():.4f} ± {sub['F1'].std(ddof=1):.4f}",
                "Mean_Best_Ep": round(float(sub["Best_Epoch"].mean()), 1),
                "Mean_Peak_RAM_MB": round(float(sub["Peak_RAM_MB"].mean()), 1),
            })
        else:
            done_seeds = ",".join(str(int(s)) for s in sub["Seed"].tolist())
            agg_rows.append({
                "Experiment": exp_key,
                "Completed_Seeds": f"{n_done} / 3 (done: {done_seeds}; remaining pending)",
                "Val_PR_AUC": "Pending (awaiting 3 seeds)",
                "Val_ROC_AUC": "Pending",
                "Precision": "Pending",
                "Recall": "Pending",
                "F1": "Pending",
                "Mean_Best_Ep": None,
                "Mean_Peak_RAM_MB": None,
            })

    return runs_df, pd.DataFrame(agg_rows)


def load_causal_and_benchmark_tracks() -> Tuple[Optional[dict], pd.DataFrame]:
    """Load pooled causal test report (E0 e120) and benchmark models table."""
    causal_test_path = RESULTS_DIR / "causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120_results.json"
    causal_res = None
    if causal_test_path.exists():
        with open(causal_test_path, encoding="utf-8") as f:
            causal_res = json.load(f)

    bench_df = pd.read_csv(CONSOLIDATED_DIR / "benchmark_models_comparison.csv")
    return causal_res, bench_df


def load_validation_transaction_catalog(exp_key: str = "E2") -> pd.DataFrame:
    """
    Build a fast lookup table of the 8,999 validation transactions (steps 30–39)
    using saved validation predictions (.npz) so the UI selector loads instantly.
    """
    exp_dir = STAGE4_DIR / EXPERIMENT_SPECS[exp_key]["folder"]
    pred_path = exp_dir / "val_predictions.npz"
    npz = np.load(pred_path, allow_pickle=True)
    df = pd.DataFrame({
        "tx_id": npz["val_tx_ids"].astype(str),
        "global_tx_idx": npz["val_global_tx_indices"].astype(int),
        "time_step": npz["val_time_step"].astype(int),
        "true_label": np.where(npz["val_y_true"] == 1, "Illicit", "Licit"),
        "saved_val_prob": npz["val_probs"].astype(float),
    })
    return df
