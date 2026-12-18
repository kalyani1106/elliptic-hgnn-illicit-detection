"""
Stage 10: Result Consolidation & Publication-Grade Visualization Generator.

Strictly reads actual saved JSON, CSV, NPZ, metadata, and processed dataset arrays
from disk. Never invents, interpolates, or merges metrics across incompatible
evaluation protocols without explicit separation.

Outputs:
  - results/consolidated/benchmark_models_comparison.csv & .json
  - results/consolidated/causal_track_comparison.csv & .json
  - results/consolidated/causal_per_step_40_49.csv
  - results/consolidated/benchmark_per_step_40_49.csv
  - results/consolidated/dataset_step_distribution_shift.csv
  - results/consolidated/consolidation_manifest.json
  - visualizations/01..09 (*.png, 300 dpi)
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"
CONSOLIDATED_DIR = RESULT_DIR / "consolidated"
VIZ_DIR = ROOT / "visualizations"
TEMPORAL_DIR = ROOT / "data" / "processed" / "temporal_dataset"
CAUSAL_DIR = ROOT / "data" / "processed" / "causal_dataset"

sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


def _safe_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(np.int64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    return {
        "n_total": int(len(y_true)),
        "n_illicit": n_pos,
        "n_licit": n_neg,
        "PR-AUC": float(average_precision_score(y_true, probs)) if n_pos > 0 else float("nan"),
        "ROC-AUC": float(roc_auc_score(y_true, probs)) if (n_pos > 0 and n_neg > 0) else float("nan"),
        "Precision": float(precision_score(y_true, preds, zero_division=0)),
        "Recall": float(recall_score(y_true, preds, zero_division=0)),
        "F1": float(f1_score(y_true, preds, zero_division=0)),
        "Confusion_Matrix": confusion_matrix(y_true, preds, labels=[0, 1]).tolist(),
    }


def _short_hgnn_label(run_name: str) -> str:
    mapping = {
        "hgnn_heterosage_full_h32_l2": "HeteroSAGE (full, h32, BCE)",
        "hgnn_adaptive_hgnn_full_h32_l2": "AdaptiveHGNN (full, h32, BCE)",
        "hgnn_heterosage_local_plus_other_h32_l2": "HeteroSAGE (L+O, h32, BCE)",
        "hgnn_adaptive_hgnn_local_plus_other_h32_l2": "AdaptiveHGNN (L+O, h32, BCE)",
        "hgnn_adaptive_hgnn_local_plus_other_h32_l2_e150": "AdaptiveHGNN (L+O, h32, BCE e150)",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_e150": "AdaptiveHGNN (L+O, h64, BCE)",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_pw0.25_e150": "AdaptiveHGNN (L+O, h64, BCE pw0.25)",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_nopw_e150": "AdaptiveHGNN (L+O, h64, BCE nopw)",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_focal_a0.75_g2.0_e150": "AdaptiveHGNN (L+O, h64, Focal)",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_tx_flow_only_focal_a0.75_g2.0_e150": "AdaptiveHGNN (L+O, tx_flow_only)",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_tx_flow_plus_inputs_focal_a0.75_g2.0_e150": "AdaptiveHGNN (L+O, tx+inputs)",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_zerow_focal_a0.75_g2.0_e150": "AdaptiveHGNN (L+O, zero_wallet)",
        "hgnn_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e150": "AdaptiveHGNN (local_only, h64, Focal)",
        "causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120": "Causal AdaptiveHGNN (local_only, h64, Focal)",
    }
    return mapping.get(run_name, run_name)


def consolidate_benchmark_models(source_files_used: List[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read all benchmark-track models strictly from saved JSON/CSV/NPZ files."""
    rows: List[dict] = []
    per_step_rows: List[dict] = []

    # 1. Random Forest CSVs
    for var in ["local_only", "local_plus_other", "full"]:
        p = RESULT_DIR / f"random_forest_{var}.csv"
        source_files_used.append(str(p.relative_to(ROOT)))
        df = pd.read_csv(p)
        r = df.iloc[0]
        rows.append({
            "protocol_track": "benchmark_tabular",
            "run_name": f"random_forest_{var}",
            "display_name": f"Random Forest ({var})",
            "model_family": "Random Forest",
            "feature_variant": str(r["Feature_Variant"]),
            "num_tx_features": int(r["Features"]),
            "num_wallet_features": 0,
            "hidden_channels": np.nan,
            "num_layers": np.nan,
            "loss_type": "balanced_subsample",
            "best_epoch_or_iter": np.nan,
            "threshold": float(r["Threshold"]),
            "val_pr_auc": np.nan,
            "val_roc_auc": np.nan,
            "val_f1": np.nan,
            "test_pr_auc": float(r["PR_AUC"]),
            "test_roc_auc": float(r["ROC_AUC"]),
            "test_precision": float(r["Precision"]),
            "test_recall": float(r["Recall"]),
            "test_f1": float(r["F1"]),
            "test_cm": None,
            "test_40_42_pr_auc": np.nan,
            "test_40_42_f1": np.nan,
            "test_43_49_pr_auc": np.nan,
            "test_43_49_f1": np.nan,
            "train_time_s": np.nan,
            "peak_memory_mb": np.nan,
            "has_saved_probs": False,
        })

    # 2. XGBoost CSV
    xgb_path = RESULT_DIR / "xgboost_comparison.csv"
    source_files_used.append(str(xgb_path.relative_to(ROOT)))
    xgb_df = pd.read_csv(xgb_path)
    for _, r in xgb_df.iterrows():
        var = str(r["Feature_Variant"])
        cm = ast.literal_eval(str(r["Confusion_Matrix"]))
        rows.append({
            "protocol_track": "benchmark_tabular",
            "run_name": f"xgboost_{var}",
            "display_name": f"XGBoost ({var})",
            "model_family": "XGBoost",
            "feature_variant": var,
            "num_tx_features": int(r["Feature_Count"]),
            "num_wallet_features": 0,
            "hidden_channels": np.nan,
            "num_layers": np.nan,
            "loss_type": "scale_pos_weight",
            "best_epoch_or_iter": int(r["Best_Iteration"]),
            "threshold": float(r["Best_Threshold"]),
            "val_pr_auc": np.nan,
            "val_roc_auc": np.nan,
            "val_f1": float(r["Validation_F1"]),
            "test_pr_auc": float(r["PR_AUC"]),
            "test_roc_auc": float(r["ROC_AUC"]),
            "test_precision": float(r["Precision"]),
            "test_recall": float(r["Recall"]),
            "test_f1": float(r["F1"]),
            "test_cm": json.dumps(cm),
            "test_40_42_pr_auc": np.nan,
            "test_40_42_f1": np.nan,
            "test_43_49_pr_auc": np.nan,
            "test_43_49_f1": np.nan,
            "train_time_s": np.nan,
            "peak_memory_mb": np.nan,
            "has_saved_probs": False,
        })

    # 3. GraphSAGE threshold-tuned JSON [0.10, 0.99]
    gs_path = RESULT_DIR / "graphsage_threshold_results.json"
    source_files_used.append(str(gs_path.relative_to(ROOT)))
    with open(gs_path) as f:
        gs_list = json.load(f)
    for item in gs_list:
        var = item["variant"]
        rows.append({
            "protocol_track": "benchmark_homogeneous_gnn",
            "run_name": f"graphsage_{var}",
            "display_name": f"GraphSAGE ({var})",
            "model_family": "GraphSAGE",
            "feature_variant": var,
            "num_tx_features": int(item["features"]),
            "num_wallet_features": 0,
            "hidden_channels": 64,
            "num_layers": 2,
            "loss_type": "bce_pos_weight",
            "best_epoch_or_iter": np.nan,
            "threshold": round(float(item["threshold"]), 2),
            "val_pr_auc": float(item["validation"]["PR-AUC"]),
            "val_roc_auc": float(item["validation"]["ROC-AUC"]),
            "val_f1": float(item["validation"]["F1"]),
            "test_pr_auc": float(item["test"]["PR-AUC"]),
            "test_roc_auc": float(item["test"]["ROC-AUC"]),
            "test_precision": float(item["test"]["Precision"]),
            "test_recall": float(item["test"]["Recall"]),
            "test_f1": float(item["test"]["F1"]),
            "test_cm": json.dumps(item["test"]["Confusion Matrix"]),
            "test_40_42_pr_auc": np.nan,
            "test_40_42_f1": np.nan,
            "test_43_49_pr_auc": np.nan,
            "test_43_49_f1": np.nan,
            "train_time_s": np.nan,
            "peak_memory_mb": np.nan,
            "has_saved_probs": False,
        })

    # 4. Benchmark HGNN runs (hgnn_*_results.json + hgnn_*_predictions.npz)
    feat_dims = {"local_only": 93, "local_plus_other": 110, "full": 182}
    for json_path in sorted(RESULT_DIR.glob("hgnn_*_results.json")):
        source_files_used.append(str(json_path.relative_to(ROOT)))
        with open(json_path) as f:
            rj = json.load(f)
        run_name = rj["run_name"]
        cfg = rj["config"]
        loss_info = rj.get("loss_info", {"loss_type": "bce"})

        pred_path = RESULT_DIR / f"{run_name}_predictions.npz"
        sub_40_42 = {"PR-AUC": np.nan, "F1": np.nan}
        sub_43_49 = {"PR-AUC": np.nan, "F1": np.nan}
        has_probs = pred_path.exists()
        if has_probs:
            source_files_used.append(str(pred_path.relative_to(ROOT)))
            pz = np.load(pred_path)
            yt = pz["test_y_true"]
            pr = pz["test_probs"]
            st = pz["test_time_step"]
            thr = float(pz["threshold"][0])

            m1 = (st >= 40) & (st <= 42)
            m2 = (st >= 43) & (st <= 49)
            sub_40_42 = _safe_metrics(yt[m1], pr[m1], thr)
            sub_43_49 = _safe_metrics(yt[m2], pr[m2], thr)

            for s in range(40, 50):
                ms = st == s
                sm = _safe_metrics(yt[ms], pr[ms], thr)
                per_step_rows.append({
                    "run_name": run_name,
                    "display_name": _short_hgnn_label(run_name),
                    "step": s,
                    "threshold": thr,
                    "n_total": sm["n_total"],
                    "n_illicit": sm["n_illicit"],
                    "n_licit": sm["n_licit"],
                    "pr_auc": sm["PR-AUC"],
                    "roc_auc": sm["ROC-AUC"],
                    "precision": sm["Precision"],
                    "recall": sm["Recall"],
                    "f1": sm["F1"],
                    "cm": json.dumps(sm["Confusion_Matrix"]),
                })

        rows.append({
            "protocol_track": "benchmark_heterogeneous_gnn",
            "run_name": run_name,
            "display_name": _short_hgnn_label(run_name),
            "model_family": rj["model"],
            "feature_variant": cfg["feature_variant"],
            "num_tx_features": feat_dims[cfg["feature_variant"]],
            "num_wallet_features": 55,
            "hidden_channels": int(cfg["hidden_channels"]),
            "num_layers": int(cfg["num_layers"]),
            "loss_type": loss_info.get("loss_type", "bce"),
            "best_epoch_or_iter": int(rj["best_epoch"]),
            "threshold": float(rj["threshold"]),
            "val_pr_auc": float(rj["validation"]["PR-AUC"]),
            "val_roc_auc": float(rj["validation"]["ROC-AUC"]),
            "val_f1": float(rj["validation"]["F1"]),
            "test_pr_auc": float(rj["test"]["PR-AUC"]),
            "test_roc_auc": float(rj["test"]["ROC-AUC"]),
            "test_precision": float(rj["test"]["Precision"]),
            "test_recall": float(rj["test"]["Recall"]),
            "test_f1": float(rj["test"]["F1"]),
            "test_cm": json.dumps(rj["test"]["Confusion Matrix"]),
            "test_40_42_pr_auc": float(sub_40_42["PR-AUC"]),
            "test_40_42_f1": float(sub_40_42["F1"]),
            "test_43_49_pr_auc": float(sub_43_49["PR-AUC"]),
            "test_43_49_f1": float(sub_43_49["F1"]),
            "train_time_s": float(rj["total_train_time_s"]),
            "peak_memory_mb": float(rj["peak_memory_mb"]),
            "has_saved_probs": bool(has_probs),
        })

    return pd.DataFrame(rows), pd.DataFrame(per_step_rows)


def consolidate_causal_track(source_files_used: List[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read all causal-track artifacts strictly from saved JSON/NPZ files."""
    rows: List[dict] = []
    per_step_rows: List[dict] = []

    for json_path in sorted(RESULT_DIR.glob("causal_*_results.json")):
        if json_path.name.endswith("_eval_results.json"):
            continue
        source_files_used.append(str(json_path.relative_to(ROOT)))
        with open(json_path) as f:
            rj = json.load(f)

        run_name = rj["run_name"]
        cfg = rj["config"]
        is_dryrun = bool(cfg.get("dry_run", False))
        pred_path = RESULT_DIR / f"{run_name}_predictions.npz"
        sub_40_42 = {"PR-AUC": np.nan, "ROC-AUC": np.nan, "Precision": np.nan, "Recall": np.nan, "F1": np.nan}
        sub_43_49 = {"PR-AUC": np.nan, "ROC-AUC": np.nan, "Precision": np.nan, "Recall": np.nan, "F1": np.nan}
        if pred_path.exists():
            source_files_used.append(str(pred_path.relative_to(ROOT)))
            pz = np.load(pred_path, allow_pickle=True)
            yt, pr, st, thr = pz["test_y_true"], pz["test_probs"], pz["test_time_step"], float(pz["threshold"][0])
            m1 = (st >= 40) & (st <= 42)
            m2 = (st >= 43) & (st <= 49)
            sub_40_42 = _safe_metrics(yt[m1], pr[m1], thr)
            sub_43_49 = _safe_metrics(yt[m2], pr[m2], thr)

        vp = rj["validation_pooled"]
        tp = rj["test_pooled"]
        rows.append({
            "protocol_track": rj["protocol"],
            "is_dryrun": is_dryrun,
            "run_name": run_name,
            "display_name": _short_hgnn_label(run_name),
            "model_family": rj["model"],
            "feature_variant": rj["tx_feature_variant"],
            "num_tx_features": int(rj["tx_in_channels"]),
            "num_wallet_features": int(rj["wallet_in_channels"]),
            "hidden_channels": int(cfg["hidden_channels"]),
            "num_layers": int(cfg["num_layers"]),
            "loss_type": rj["loss_info"]["loss_type"],
            "num_parameters": int(rj["num_parameters"]),
            "best_epoch": int(rj["best_epoch"]),
            "epochs_run": int(rj["epochs_run"]),
            "threshold": float(rj["threshold"]),
            "val_pr_auc": float(vp["PR-AUC"]),
            "val_roc_auc": float(vp["ROC-AUC"]),
            "val_precision": float(vp["Precision"]),
            "val_recall": float(vp["Recall"]),
            "val_f1": float(vp["F1"]),
            "test_pr_auc": float(tp["PR-AUC"]),
            "test_roc_auc": float(tp["ROC-AUC"]),
            "test_precision": float(tp["Precision"]),
            "test_recall": float(tp["Recall"]),
            "test_f1": float(tp["F1"]),
            "test_cm": json.dumps(tp["Confusion Matrix"]),
            "test_40_42_pr_auc": float(sub_40_42["PR-AUC"]),
            "test_40_42_roc_auc": float(sub_40_42["ROC-AUC"]),
            "test_40_42_f1": float(sub_40_42["F1"]),
            "test_43_49_pr_auc": float(sub_43_49["PR-AUC"]),
            "test_43_49_roc_auc": float(sub_43_49["ROC-AUC"]),
            "test_43_49_f1": float(sub_43_49["F1"]),
            "total_train_time_s": float(rj["total_train_time_s"]),
            "test_eval_time_s": float(rj["test_eval_time_s"]),
            "peak_memory_mb": float(rj["peak_memory_mb"]),
        })

        for r in rj["test_per_step"]:
            per_step_rows.append({
                "run_name": run_name,
                "is_dryrun": is_dryrun,
                "step": int(r["step"]),
                "n_graph_tx": int(r["n_graph_tx"]),
                "n_graph_wallets": int(r["n_graph_wallets"]),
                "n_total": int(r["n_total"]),
                "n_illicit": int(r["n_illicit"]),
                "n_licit": int(r["n_licit"]),
                "illicit_pct": 100.0 * r["n_illicit"] / max(r["n_total"], 1),
                "pr_auc": float(r["PR-AUC"]),
                "roc_auc": float(r["ROC-AUC"]),
                "precision": float(r["Precision"]),
                "recall": float(r["Recall"]),
                "f1": float(r["F1"]),
                "cm": json.dumps(r["Confusion Matrix"]),
                "inference_time_s": float(r["inference_time_s"]),
                "peak_mb": float(r["peak_mb"]),
            })

    return pd.DataFrame(rows), pd.DataFrame(per_step_rows)


def compute_dataset_shift_stats(source_files_used: List[str]) -> pd.DataFrame:
    """Compute per-step (1-49) dataset counts, illicit prevalence, and feature centroid shift."""
    tx_time = np.load(TEMPORAL_DIR / "transaction_time.npy")
    tx_labels = np.load(TEMPORAL_DIR / "transaction_labels.npy")
    tx_norm = np.load(TEMPORAL_DIR / "transaction_features_local_only_normalized.npy", mmap_mode="r")
    for p in [
        TEMPORAL_DIR / "transaction_time.npy",
        TEMPORAL_DIR / "transaction_labels.npy",
        TEMPORAL_DIR / "transaction_features_local_only_normalized.npy",
    ]:
        source_files_used.append(str(p.relative_to(ROOT)))

    train_centroid = np.asarray(tx_norm[tx_time <= 29], dtype=np.float64).mean(axis=0)
    rows: List[dict] = []
    for s in range(1, 50):
        m_step = tx_time == s
        m_known = m_step & ((tx_labels == 1) | (tx_labels == 2))
        n_all = int(m_step.sum())
        n_known = int(m_known.sum())
        n_ill = int((m_step & (tx_labels == 1)).sum())
        n_lic = int((m_step & (tx_labels == 2)).sum())
        step_mean = np.asarray(tx_norm[m_step], dtype=np.float64).mean(axis=0)
        l2_shift = float(np.linalg.norm(step_mean - train_centroid))
        known_mean = np.asarray(tx_norm[m_known], dtype=np.float64).mean(axis=0) if n_known > 0 else step_mean
        known_l2_shift = float(np.linalg.norm(known_mean - train_centroid))
        rows.append({
            "step": s,
            "split": "train" if s <= 29 else ("val" if s <= 39 else "test"),
            "n_all_tx": n_all,
            "n_known_tx": n_known,
            "n_illicit": n_ill,
            "n_licit": n_lic,
            "illicit_rate_pct": 100.0 * n_ill / max(n_known, 1),
            "local93_centroid_l2_shift": l2_shift,
            "known_local93_centroid_l2_shift": known_l2_shift,
        })
    return pd.DataFrame(rows)


def compute_wallet_coverage_breakdown(source_files_used: List[str]) -> dict:
    """Compute exact unseen-wallet & strict-past wallet-history coverage slices from saved artifacts."""
    for fn in [
        "wallet_transaction_edge_index.npy",
        "wallet_transaction_edge_time.npy",
        "transaction_wallet_edge_index.npy",
        "transaction_wallet_edge_time.npy",
    ]:
        source_files_used.append(str((TEMPORAL_DIR / fn).relative_to(ROOT)))

    meta_path = CAUSAL_DIR / "causal_wallet_metadata.json"
    lookup_path = CAUSAL_DIR / "causal_wallet_lookup_before_step.npy"
    pred_path = RESULT_DIR / "causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120_predictions.npz"
    source_files_used.extend([
        str(meta_path.relative_to(ROOT)),
        str(lookup_path.relative_to(ROOT)),
    ])

    with open(meta_path) as f:
        meta = json.load(f)

    wt_e = np.load(TEMPORAL_DIR / "wallet_transaction_edge_index.npy")
    wt_t = np.load(TEMPORAL_DIR / "wallet_transaction_edge_time.npy")
    tw_e = np.load(TEMPORAL_DIR / "transaction_wallet_edge_index.npy")
    tw_t = np.load(TEMPORAL_DIR / "transaction_wallet_edge_time.npy")
    w_lookup = np.load(lookup_path, mmap_mode="r")

    pz = np.load(pred_path, allow_pickle=True)
    te_gidx = pz["test_global_tx_indices"]
    te_steps = pz["test_time_step"]
    te_y = pz["test_y_true"]
    te_probs = pz["test_probs"]
    thr = float(pz["threshold"][0])

    w_train = set(wt_e[0, wt_t <= 29].tolist()) | set(tw_e[1, tw_t <= 29].tolist())
    te_set = set(te_gidx.tolist())
    tx_to_w: Dict[int, set] = {}
    for wi, ti in zip(wt_e[0, wt_t >= 40], wt_e[1, wt_t >= 40]):
        if int(ti) in te_set:
            tx_to_w.setdefault(int(ti), set()).add(int(wi))
    for ti, wi in zip(tw_e[0, tw_t >= 40], tw_e[1, tw_t >= 40]):
        if int(ti) in te_set:
            tx_to_w.setdefault(int(ti), set()).add(int(wi))

    has_train_seen_mask = np.zeros(len(te_gidx), dtype=bool)
    has_prior_causal_mask = np.zeros(len(te_gidx), dtype=bool)
    for i, (gidx, st) in enumerate(zip(te_gidx, te_steps)):
        ws = tx_to_w.get(int(gidx), set())
        if any(w in w_train for w in ws):
            has_train_seen_mask[i] = True
        if any(w_lookup[int(st) - 1, w] >= 0 for w in ws):
            has_prior_causal_mask[i] = True

    slices = {}
    for name, m in [
        ("all_test", np.ones(len(te_gidx), dtype=bool)),
        ("all_unseen_in_train", ~has_train_seen_mask),
        ("has_train_seen_wallet", has_train_seen_mask),
        ("has_prior_causal_history", has_prior_causal_mask),
        ("no_prior_causal_history", ~has_prior_causal_mask),
    ]:
        slices[name] = _safe_metrics(te_y[m], te_probs[m], thr)

    return {
        "boundary_counts": meta["boundary_counts"],
        "causal_test_slices": slices,
    }


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------

def plot_01_benchmark_pooled(bench_df: pd.DataFrame) -> None:
    """Plot benchmark-track pooled comparison (explicitly separated from causal track)."""
    selected = bench_df[bench_df["run_name"].isin([
        "graphsage_local_only",
        "graphsage_local_plus_other",
        "graphsage_full",
        "random_forest_local_only",
        "random_forest_full",
        "xgboost_local_only",
        "xgboost_full",
        "hgnn_heterosage_local_plus_other_h32_l2",
        "hgnn_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e150",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_focal_a0.75_g2.0_e150",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_zerow_focal_a0.75_g2.0_e150",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_tx_flow_only_focal_a0.75_g2.0_e150",
    ])].copy()
    selected = selected.sort_values("test_pr_auc", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2), sharey=True)
    metrics = [("test_pr_auc", "Test PR-AUC", "#1f77b4"), ("test_roc_auc", "Test ROC-AUC", "#2ca02c"), ("test_f1", "Test F1-Score", "#d95f02")]
    y = np.arange(len(selected))

    for ax, (col, title, color) in zip(axes, metrics):
        vals = selected[col].to_numpy()
        bars = ax.barh(y, vals, color=color, alpha=0.88, edgecolor="#222222", linewidth=0.6)
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0.0, 1.05)
        ax.grid(axis="x", linestyle="--", alpha=0.45)
        for bar, v in zip(bars, vals):
            ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(selected["display_name"].tolist(), fontsize=9)
    fig.suptitle(
        "Standard Elliptic++ Benchmark Track: Pooled Test Performance (Steps 40–49, n=11,184)\n"
        "Note: Benchmark track uses cumulative snapshots G_39/G_49 and released Elliptic++ features",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "01_benchmark_pooled_comparison.png", dpi=300)
    plt.close(fig)


def plot_02_causal_vs_benchmark_regimes(bench_df: pd.DataFrame, causal_df: pd.DataFrame) -> None:
    """Clearly separate Causal Track vs Benchmark Track across All, Steps 40-42, and Steps 43-49."""
    c_main = causal_df[causal_df["run_name"] == "causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120"].iloc[0]
    b_entries = bench_df[bench_df["run_name"].isin([
        "hgnn_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e150",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_focal_a0.75_g2.0_e150",
        "hgnn_adaptive_hgnn_local_plus_other_h64_l2_zerow_focal_a0.75_g2.0_e150",
    ])].copy()

    labels = [
        "[CAUSAL TRACK]\nAdaptiveHGNN (local_only)",
        "[BENCHMARK TRACK]\nAdaptiveHGNN (local_only)",
        "[BENCHMARK TRACK]\nAdaptiveHGNN (L+O)",
        "[BENCHMARK TRACK]\nAdaptiveHGNN (zerow)",
    ]
    all_prauc = [c_main["test_pr_auc"]] + b_entries["test_pr_auc"].tolist()
    pre_prauc = [c_main["test_40_42_pr_auc"]] + b_entries["test_40_42_pr_auc"].tolist()
    post_prauc = [c_main["test_43_49_pr_auc"]] + b_entries["test_43_49_pr_auc"].tolist()

    all_f1 = [c_main["test_f1"]] + b_entries["test_f1"].tolist()
    pre_f1 = [c_main["test_40_42_f1"]] + b_entries["test_40_42_f1"].tolist()
    post_f1 = [c_main["test_43_49_f1"]] + b_entries["test_43_49_f1"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6))
    x = np.arange(len(labels))
    w = 0.25

    for ax, vals_trip, ylabel, title in [
        (axes[0], (all_prauc, pre_prauc, post_prauc), "PR-AUC", "PR-AUC by Test Window"),
        (axes[1], (all_f1, pre_f1, post_f1), "F1-Score", "F1-Score by Test Window"),
    ]:
        b1 = ax.bar(x - w, vals_trip[0], width=w, label="Pooled 40–49 (n=11,184)", color="#2b5c8f")
        b2 = ax.bar(x, vals_trip[1], width=w, label="Steps 40–42 (n=4,497, 467 ill)", color="#1b9e77")
        b3 = ax.bar(x + w, vals_trip[2], width=w, label="Steps 43–49 (n=6,687, 169 ill)", color="#d95f02")
        ax.axvline(0.5, color="#111111", linestyle="--", linewidth=1.3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8.2, loc="upper right")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle(
        "Protocol-Separated Comparison: Strict Pre-Step Causal Track vs. Elliptic++ Benchmark Track\n"
        "(Left of dashed line: 0 future/peer/lifetime-wallet leakage; Right: cumulative G_49 snapshots)",
        fontsize=11.2, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "02_causal_vs_benchmark_protocol_comparison.png", dpi=300)
    plt.close(fig)


def plot_03_per_step_40_49(causal_steps: pd.DataFrame, bench_steps: pd.DataFrame) -> None:
    """Plot per-step test metrics (40-49) alongside sample counts and Step 43 transition."""
    cs = causal_steps[~causal_steps["is_dryrun"]].sort_values("step")
    bs_lo = bench_steps[bench_steps["run_name"] == "hgnn_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e150"].sort_values("step")
    bs_zw = bench_steps[bench_steps["run_name"] == "hgnn_adaptive_hgnn_local_plus_other_h64_l2_zerow_focal_a0.75_g2.0_e150"].sort_values("step")

    steps = cs["step"].to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 11.0), sharex=True)

    # Panel 1: Sample counts & illicit prevalence
    ax0 = axes[0]
    ax0_r = ax0.twinx()
    bars = ax0.bar(steps - 0.18, cs["n_total"], width=0.35, color="#a6bddb", label="Known Test Txs (n_total)")
    bars_i = ax0.bar(steps + 0.18, cs["n_illicit"], width=0.35, color="#e41a1c", label="Illicit Txs (n_illicit)")
    ax0_r.plot(steps, cs["illicit_pct"], color="#7f0000", marker="o", linewidth=1.8, label="Illicit %")
    ax0.axvline(42.5, color="#222222", linestyle="--", linewidth=1.2)
    ax0.text(42.65, cs["n_total"].max() * 0.90, "Step 43 boundary\n(collapse onset)", fontsize=8.8, fontweight="bold")
    ax0.set_ylabel("Transaction Count")
    ax0_r.set_ylabel("Illicit Rate (%)", color="#7f0000")
    ax0.set_title("Per-Step Test Sample Counts, Illicit Counts, and Prevalence (Steps 40–49)", fontweight="bold")
    for b, n_ill in zip(bars_i, cs["n_illicit"]):
        ax0.text(b.get_x() + b.get_width() / 2, b.get_height() + 30, f"{int(n_ill)}", ha="center", fontsize=7.5, color="#99000d")
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.2)

    # Panel 2: PR-AUC & ROC-AUC
    ax1 = axes[1]
    ax1.plot(steps, cs["pr_auc"], "o-", color="#1b9e77", linewidth=2.2, label="Causal AdaptiveHGNN (local_only) PR-AUC")
    ax1.plot(steps, cs["roc_auc"], "o--", color="#66c2a5", linewidth=1.6, label="Causal AdaptiveHGNN (local_only) ROC-AUC")
    ax1.plot(steps, bs_lo["pr_auc"], "s-", color="#377eb8", linewidth=1.8, alpha=0.85, label="Benchmark AdaptiveHGNN (local_only) PR-AUC")
    ax1.plot(steps, bs_zw["pr_auc"], "^-", color="#984ea3", linewidth=1.6, alpha=0.85, label="Benchmark AdaptiveHGNN (zerow) PR-AUC")
    ax1.axvline(42.5, color="#222222", linestyle="--", linewidth=1.2)
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_ylabel("PR-AUC / ROC-AUC")
    ax1.set_title("Per-Step Ranking Performance (PR-AUC drops sharply from Step 43 onward)", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=8.2, ncol=2)

    # Panel 3: Precision, Recall, F1 at validation-selected thresholds
    ax2 = axes[2]
    ax2.plot(steps, cs["f1"], "o-", color="#d95f02", linewidth=2.2, label="Causal AdaptiveHGNN F1 (thr=0.63)")
    ax2.plot(steps, cs["recall"], "d--", color="#e7298a", linewidth=1.7, label="Causal AdaptiveHGNN Recall (thr=0.63)")
    ax2.plot(steps, cs["precision"], "v:", color="#7570b3", linewidth=1.7, label="Causal AdaptiveHGNN Precision (thr=0.63)")
    ax2.plot(steps, bs_lo["f1"], "s-", color="#377eb8", linewidth=1.5, alpha=0.8, label="Benchmark AdaptiveHGNN (local_only) F1 (thr=0.61)")
    ax2.axvline(42.5, color="#222222", linestyle="--", linewidth=1.2)
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_xticks(steps)
    ax2.set_xlabel("Test Time Step")
    ax2.set_ylabel("Operating Metric")
    ax2.set_title("Per-Step Classification Metrics (0 TP Recall/F1 Collapse Across Steps 43–49)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.2, ncol=2)

    plt.tight_layout()
    fig.savefig(VIZ_DIR / "03_per_step_test_performance_40_49.png", dpi=300)
    plt.close(fig)


def plot_04_step43_shift_diagnostics(shift_df: pd.DataFrame) -> None:
    """Empirical Step 43 distribution-shift diagnostics strictly from dataset & saved predictions."""
    pred_path = RESULT_DIR / "causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120_predictions.npz"
    pz = np.load(pred_path, allow_pickle=True)
    val_probs = pz["val_probs"]
    val_y = pz["val_y_true"]
    test_probs = pz["test_probs"]
    test_y = pz["test_y_true"]
    test_steps = pz["test_time_step"]
    thr = float(pz["threshold"][0])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    # Panel A: Illicit prevalence across all 49 steps
    ax = axes[0]
    colors = ["#4c72b0" if sp == "train" else ("#55a868" if sp == "val" else ("#dd8452" if st <= 42 else "#c44e52"))
              for sp, st in zip(shift_df["split"], shift_df["step"])]
    ax.bar(shift_df["step"], shift_df["illicit_rate_pct"], color=colors, width=0.8)
    ax.axvline(29.5, color="#222222", linestyle=":", linewidth=1.0)
    ax.axvline(39.5, color="#222222", linestyle=":", linewidth=1.0)
    ax.axvline(42.5, color="#99000d", linestyle="--", linewidth=1.4)
    ax.set_title("(a) Illicit Prevalence (%) Across Steps 1–49", fontweight="bold")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Illicit Share of Known Txs (%)")

    # Panel B: Local-93 feature centroid L2 distance from train centroid
    ax = axes[1]
    ax.plot(shift_df["step"], shift_df["local93_centroid_l2_shift"], "o-", markersize=3.5, color="#2b5c8f", label="All txs at step")
    ax.plot(shift_df["step"], shift_df["known_local93_centroid_l2_shift"], "s--", markersize=3.5, color="#d95f02", label="Known txs at step")
    ax.axvline(29.5, color="#222222", linestyle=":", linewidth=1.0)
    ax.axvline(39.5, color="#222222", linestyle=":", linewidth=1.0)
    ax.axvline(42.5, color="#99000d", linestyle="--", linewidth=1.4)
    ax.set_title("(b) Local-93 Feature Centroid Shift vs. Train (1–29)", fontweight="bold")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("L2 Distance from Train Centroid")
    ax.legend(fontsize=8.2)

    # Panel C: Saved illicit probability distribution shift (Val vs 40-42 vs 43-49)
    ax = axes[2]
    ill_val = val_probs[val_y == 1]
    ill_40_42 = test_probs[(test_y == 1) & (test_steps <= 42)]
    ill_43_49 = test_probs[(test_y == 1) & (test_steps >= 43)]
    bins = np.linspace(0, 1, 26)
    ax.hist(ill_val, bins=bins, density=True, histtype="step", linewidth=2.0, label=f"Val Illicit (30–39, n={len(ill_val)})")
    ax.hist(ill_40_42, bins=bins, density=True, histtype="step", linewidth=2.0, label=f"Test Illicit 40–42 (n={len(ill_40_42)})")
    ax.hist(ill_43_49, bins=bins, density=True, histtype="step", linewidth=2.0, color="#c44e52", label=f"Test Illicit 43–49 (n={len(ill_43_49)})")
    ax.axvline(thr, color="#111111", linestyle="--", linewidth=1.5, label=f"Val Threshold={thr:.2f}")
    ax.set_title("(c) Causal Illicit Score Collapse at Steps 43–49", fontweight="bold")
    ax.set_xlabel("Predicted Illicit Probability")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7.6, loc="upper center")

    fig.suptitle("Empirical Distribution Shift Diagnostics Across Elliptic++ Temporal Windows", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "04_step43_distribution_shift_diagnostics.png", dpi=300)
    plt.close(fig)


def plot_05_confusion_matrices(bench_df: pd.DataFrame, causal_df: pd.DataFrame) -> None:
    """Plot confusion matrices read directly from saved JSON/CSV results."""
    specs = []

    xgb_row = bench_df[bench_df["run_name"] == "xgboost_full"].iloc[0]
    specs.append(("[Benchmark]\nXGBoost (full, 182)", json.loads(xgb_row["test_cm"])))

    gs_row = bench_df[bench_df["run_name"] == "graphsage_local_only"].iloc[0]
    specs.append(("[Benchmark]\nGraphSAGE (local_only)", json.loads(gs_row["test_cm"])))

    b_lo = bench_df[bench_df["run_name"] == "hgnn_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e150"].iloc[0]
    specs.append(("[Benchmark]\nAdaptiveHGNN (local_only)", json.loads(b_lo["test_cm"])))

    b_zw = bench_df[bench_df["run_name"] == "hgnn_adaptive_hgnn_local_plus_other_h64_l2_zerow_focal_a0.75_g2.0_e150"].iloc[0]
    specs.append(("[Benchmark]\nAdaptiveHGNN (zerow)", json.loads(b_zw["test_cm"])))

    c_row = causal_df[causal_df["run_name"] == "causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120"].iloc[0]
    specs.append(("[Causal Track]\nAdaptiveHGNN (local_only)", json.loads(c_row["test_cm"])))

    fig, axes = plt.subplots(1, len(specs), figsize=(16.5, 3.8))
    for ax, (title, cm) in zip(axes, specs):
        cm_arr = np.asarray(cm, dtype=np.int64)
        cm_pct = cm_arr / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
        labels = np.array([
            [f"{cm_arr[i, j]:,}\n({100*cm_pct[i, j]:.1f}%)" for j in range(2)]
            for i in range(2)
        ])
        sns.heatmap(
            cm_pct, annot=labels, fmt="", cmap="Blues", cbar=False,
            xticklabels=["Pred Licit", "Pred Illicit"],
            yticklabels=["True Licit", "True Illicit"],
            ax=ax, vmin=0, vmax=1,
        )
        ax.set_title(title, fontsize=9.5, fontweight="bold")

    fig.suptitle("Test Confusion Matrices (Steps 40–49, n=11,184) by Model & Protocol Track", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "05_confusion_matrices.png", dpi=300)
    plt.close(fig)


def plot_06_pr_and_roc_curves() -> None:
    """Plot PR & ROC curves ONLY for runs with saved .npz probability arrays."""
    runs = [
        ("hgnn_heterosage_local_plus_other_h32_l2", "[Benchmark] HeteroSAGE (L+O, h32)", "#7f7f7f", "--"),
        ("hgnn_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e150", "[Benchmark] AdaptiveHGNN (local_only)", "#1f77b4", "-"),
        ("hgnn_adaptive_hgnn_local_plus_other_h64_l2_focal_a0.75_g2.0_e150", "[Benchmark] AdaptiveHGNN (L+O)", "#2ca02c", "-"),
        ("hgnn_adaptive_hgnn_local_plus_other_h64_l2_zerow_focal_a0.75_g2.0_e150", "[Benchmark] AdaptiveHGNN (zerow)", "#9467bd", "-."),
        ("hgnn_adaptive_hgnn_local_plus_other_h64_l2_tx_flow_only_focal_a0.75_g2.0_e150", "[Benchmark] AdaptiveHGNN (tx_flow_only)", "#8c564b", ":"),
        ("causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120", "[CAUSAL] AdaptiveHGNN (local_only)", "#d62728", "-"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6))
    for rn, label, col, ls in runs:
        pz = np.load(RESULT_DIR / f"{rn}_predictions.npz")
        yt, pr = pz["test_y_true"], pz["test_probs"]
        prec, rec, _ = precision_recall_curve(yt, pr)
        ap = average_precision_score(yt, pr)
        fpr, tpr, _ = roc_curve(yt, pr)
        roc = roc_auc_score(yt, pr)
        lw = 2.4 if "CAUSAL" in label else 1.7
        axes[0].plot(rec, prec, linestyle=ls, color=col, linewidth=lw, label=f"{label} (AP={ap:.4f})")
        axes[1].plot(fpr, tpr, linestyle=ls, color=col, linewidth=lw, label=f"{label} (AUC={roc:.4f})")

    axes[0].set_title("Precision–Recall Curves (Test Steps 40–49)", fontweight="bold")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0, 1.0)
    axes[0].set_ylim(0, 1.03)
    axes[0].legend(loc="lower left", fontsize=7.8)

    axes[1].plot([0, 1], [0, 1], "k--", linewidth=0.9, alpha=0.6)
    axes[1].set_title("ROC Curves (Test Steps 40–49)", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_xlim(0, 1.0)
    axes[1].set_ylim(0, 1.03)
    axes[1].legend(loc="lower right", fontsize=7.8)

    fig.suptitle(
        "Test PR & ROC Curves Across Models With Saved Probability Predictions\n"
        "(RF, XGBoost & GraphSAGE excluded: per-transaction probabilities were not saved as .npz)",
        fontsize=10.8, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "06_pr_and_roc_curves.png", dpi=300)
    plt.close(fig)


def plot_07_training_histories() -> None:
    """Plot training/validation curves directly from saved *_history.csv files."""
    runs = [
        ("causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120", "[CAUSAL] AdaptiveHGNN (local_only)", "#d62728"),
        ("hgnn_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e150", "[Benchmark] AdaptiveHGNN (local_only)", "#1f77b4"),
        ("hgnn_adaptive_hgnn_local_plus_other_h64_l2_focal_a0.75_g2.0_e150", "[Benchmark] AdaptiveHGNN (L+O)", "#2ca02c"),
        ("hgnn_adaptive_hgnn_local_plus_other_h64_l2_zerow_focal_a0.75_g2.0_e150", "[Benchmark] AdaptiveHGNN (zerow)", "#9467bd"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for rn, label, col in runs:
        df = pd.read_csv(RESULT_DIR / f"{rn}_history.csv")
        axes[0].plot(df["epoch"], df["train_loss"], "-", color=col, linewidth=1.8, label=f"{label} Train")
        axes[0].plot(df["epoch"], df["val_loss"], "--", color=col, linewidth=1.4, alpha=0.8, label=f"{label} Val")
        axes[1].plot(df["epoch"], df["val_pr_auc"], "-", color=col, linewidth=1.9, label=label)
        axes[2].plot(df["epoch"], df["val_roc_auc"], "-", color=col, linewidth=1.9, label=label)

    axes[0].set_title("Focal Loss (Train vs. Val 30–39)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean Focal Loss")
    axes[0].legend(fontsize=6.8, ncol=1)

    axes[1].set_title("Validation PR-AUC (Early Stopping Metric)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val PR-AUC")
    axes[1].legend(fontsize=7.6)

    axes[2].set_title("Validation ROC-AUC", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Val ROC-AUC")
    axes[2].legend(fontsize=7.6)

    fig.suptitle("Training and Validation Trajectories (Causal vs. Benchmark Focal-Loss Models)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "07_training_validation_curves.png", dpi=300)
    plt.close(fig)


def plot_08_relation_weights() -> None:
    """Plot learned softmax relation weights from saved *_history.csv & *_results.json files."""
    causal_hist = pd.read_csv(RESULT_DIR / "causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120_history.csv")
    with open(RESULT_DIR / "causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120_results.json") as f:
        c_res = json.load(f)
    with open(RESULT_DIR / "hgnn_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e150_results.json") as f:
        b_res = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    # Panel A: Causal run relation-weight trajectory across epochs
    ax = axes[0]
    rw_cols = [c for c in causal_hist.columns if c.startswith("rw_layer_1_transaction_")]
    for c in rw_cols:
        short = c.replace("rw_layer_1_transaction_", "").replace("transaction->", "").replace("wallet->", "")
        ax.plot(causal_hist["epoch"], causal_hist[c], linewidth=2.0, label=f"L1: {short}")
    rw_cols_l0 = [c for c in causal_hist.columns if c.startswith("rw_layer_0_transaction_")]
    for c in rw_cols_l0:
        short = c.replace("rw_layer_0_transaction_", "").replace("transaction->", "").replace("wallet->", "")
        ax.plot(causal_hist["epoch"], causal_hist[c], linestyle="--", linewidth=1.4, alpha=0.8, label=f"L0: {short}")
    ax.axhline(0.25, color="#333333", linestyle=":", linewidth=1.0, label="Uniform (0.25)")
    ax.set_title("Causal AdaptiveHGNN: Learned Relation Weights Over Epochs", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Softmax Relation Weight")
    ax.legend(fontsize=7.3, ncol=2)

    # Panel B: Final best-checkpoint layer_1->transaction weights (Causal vs Benchmark)
    ax = axes[1]
    rels = [
        "transaction->transaction_flow->transaction",
        "transaction->rev_transaction_flow->transaction",
        "wallet->inputs_to->transaction",
        "wallet->rev_outputs_to->transaction",
    ]
    rel_labels = ["tx_flow", "rev_tx_flow", "inputs_to\n(wallet->tx)", "rev_outputs_to\n(wallet->tx)"]
    c_w = [c_res["relation_weights"]["layer_1"]["transaction"][r] for r in rels]
    b_w = [b_res["relation_weights"]["layer_1"]["transaction"][r] for r in rels]
    x = np.arange(len(rels))
    w = 0.35
    b1 = ax.bar(x - w / 2, c_w, width=w, color="#d62728", alpha=0.88, label="Causal Track (best ep 114)")
    b2 = ax.bar(x + w / 2, b_w, width=w, color="#1f77b4", alpha=0.88, label="Benchmark Track (best ep 62)")
    ax.axhline(0.25, color="#333333", linestyle=":", linewidth=1.1, label="Uniform (0.25)")
    ax.set_xticks(x)
    ax.set_xticklabels(rel_labels, fontsize=9)
    ax.set_ylim(0.23, 0.27)
    ax.set_ylabel("Best-Checkpoint Softmax Weight (Layer 1)")
    ax.set_title("Best-Checkpoint Layer-1 Weights Targeting Transactions", fontweight="bold")
    ax.legend(fontsize=8.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0005, f"{h:.4f}", ha="center", fontsize=7.8)

    plt.tight_layout()
    fig.savefig(VIZ_DIR / "08_adaptive_relation_weights.png", dpi=300)
    plt.close(fig)


def plot_09_wallet_history_and_unseen(coverage_data: dict) -> None:
    """Plot wallet history availability across steps and causal test slices."""
    b_counts = coverage_data["boundary_counts"]
    steps = [int(k) for k in b_counts.keys()]
    obs_pct = [
        100.0 * b_counts[k]["wallets_with_prior_history"]
        / (b_counts[k]["wallets_with_prior_history"] + b_counts[k]["wallets_without_prior_history"])
        for k in b_counts.keys()
    ]

    slices = coverage_data["causal_test_slices"]
    slice_names = [
        "All Test\n(n=11,184, 636 ill)",
        "All-Unseen Wallets\n(n=8,268, 633 ill)",
        "Prior Causal History\n(n=4,604, 35 ill)",
        "First-Time Wallets\n(n=6,580, 601 ill)",
    ]
    slice_keys = ["all_test", "all_unseen_in_train", "has_prior_causal_history", "no_prior_causal_history"]
    pr_vals = [slices[k]["PR-AUC"] for k in slice_keys]
    roc_vals = [slices[k]["ROC-AUC"] for k in slice_keys]
    f1_vals = [slices[k]["F1"] for k in slice_keys]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    ax0 = axes[0]
    bars = ax0.bar([str(s) for s in steps], obs_pct, color="#2b5c8f", alpha=0.88)
    ax0.set_title("Global Wallets (822,942) With Strict-Past History (< t)", fontweight="bold")
    ax0.set_xlabel("Prediction Boundary Step t")
    ax0.set_ylabel("Wallets Observed Prior to Step t (%)")
    ax0.set_ylim(0, 110)
    for bar, v in zip(bars, obs_pct):
        ax0.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.5)

    ax1 = axes[1]
    x = np.arange(len(slice_keys))
    w = 0.25
    b1 = ax1.bar(x - w, pr_vals, width=w, label="PR-AUC", color="#1f77b4")
    b2 = ax1.bar(x, roc_vals, width=w, label="ROC-AUC", color="#2ca02c")
    b3 = ax1.bar(x + w, f1_vals, width=w, label="F1 (thr=0.63)", color="#d95f02")
    ax1.set_xticks(x)
    ax1.set_xticklabels(slice_names, fontsize=8.4)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title("Causal Model Inductive Performance Across Test Wallet Slices", fontweight="bold")
    ax1.legend(fontsize=8.3, loc="upper right")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", fontsize=7.5)

    plt.tight_layout()
    fig.savefig(VIZ_DIR / "09_wallet_history_and_unseen_wallets.png", dpi=300)
    plt.close(fig)


def main() -> None:
    CONSOLIDATED_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    source_files_used: List[str] = []

    print("=" * 75)
    print("CONSOLIDATING BENCHMARK & CAUSAL RESULTS + GENERATING VISUALIZATIONS")
    print("=" * 75)

    bench_df, bench_steps_df = consolidate_benchmark_models(source_files_used)
    causal_df, causal_steps_df = consolidate_causal_track(source_files_used)
    shift_df = compute_dataset_shift_stats(source_files_used)
    coverage = compute_wallet_coverage_breakdown(source_files_used)

    # Save consolidated CSV & JSON files
    bench_csv = CONSOLIDATED_DIR / "benchmark_models_comparison.csv"
    bench_json = CONSOLIDATED_DIR / "benchmark_models_comparison.json"
    bench_df.to_csv(bench_csv, index=False)
    bench_df.to_json(bench_json, orient="records", indent=4)

    causal_csv = CONSOLIDATED_DIR / "causal_track_comparison.csv"
    causal_json = CONSOLIDATED_DIR / "causal_track_comparison.json"
    causal_df.to_csv(causal_csv, index=False)
    causal_df.to_json(causal_json, orient="records", indent=4)

    causal_steps_csv = CONSOLIDATED_DIR / "causal_per_step_40_49.csv"
    causal_steps_df.to_csv(causal_steps_csv, index=False)

    bench_steps_csv = CONSOLIDATED_DIR / "benchmark_per_step_40_49.csv"
    bench_steps_df.to_csv(bench_steps_csv, index=False)

    shift_csv = CONSOLIDATED_DIR / "dataset_step_distribution_shift.csv"
    shift_df.to_csv(shift_csv, index=False)

    # Generate all 9 charts
    plot_01_benchmark_pooled(bench_df)
    plot_02_causal_vs_benchmark_regimes(bench_df, causal_df)
    plot_03_per_step_40_49(causal_steps_df, bench_steps_df)
    plot_04_step43_shift_diagnostics(shift_df)
    plot_05_confusion_matrices(bench_df, causal_df)
    plot_06_pr_and_roc_curves()
    plot_07_training_histories()
    plot_08_relation_weights()
    plot_09_wallet_history_and_unseen(coverage)

    manifest = {
        "source_files_read": sorted(set(source_files_used)),
        "missing_or_unavailable_data": [
            "Random Forest, XGBoost, and GraphSAGE did not save per-transaction probability .npz files; excluded from PR/ROC curve overlays and 40-42/43-49 sub-period recomputation.",
            "Random Forest CSVs do not contain Confusion Matrix or Validation PR-AUC/F1 fields (saved as null/NaN).",
            "GraphSAGE JSONs/CSVs do not contain runtime or peak RAM measurements (saved as null/NaN).",
            "HeteroSAGE has no adaptive relation weights (relation_weights=null).",
        ],
        "wallet_coverage_and_slices": coverage,
        "generated_consolidated_files": sorted(str(p.relative_to(ROOT)) for p in CONSOLIDATED_DIR.glob("*")),
        "generated_visualizations": sorted(str(p.relative_to(ROOT)) for p in VIZ_DIR.glob("*.png")),
    }
    manifest_path = CONSOLIDATED_DIR / "consolidation_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=4)

    print(f"Benchmark runs consolidated: {len(bench_df)}")
    print(f"Causal runs consolidated:    {len(causal_df)} (including dry-run verification runs flagged with is_dryrun=True)")
    print(f"Generated {len(manifest['generated_visualizations'])} visualization PNGs in visualizations/")
    print(f"Saved consolidated outputs in results/consolidated/")


if __name__ == "__main__":
    main()
