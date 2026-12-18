"""
Stage 4: Controlled Seed-42 Ablation Runner & Comparison Generator.

Experiment Matrix (strictly pre-step causal, train 1-29, val 30-39, test 40-49 UNTOUCHED):
  E0: Original AdaptiveRelationHGNN baseline (h=64, l=2, local_only 93 + causal wallet 27)
  E1: CausalTempFreqHGNN(freq_mode='none', use_time_encoder=True)       -> Raw + Time2Vec + 2-way Gate
  E2: CausalTempFreqHGNN(freq_mode='fixed_haar', use_time_encoder=True) -> Fixed Haar + Time2Vec + 3-way Gate
  E3: CausalTempFreqHGNN(freq_mode='adaptive_mlp', use_time_encoder=True) -> Adaptive MLP (use_fft=False) + Time2Vec + 3-way Gate
  E4: CausalTempFreqHGNN(freq_mode='adaptive_fft', use_time_encoder=True) -> Adaptive FFT (use_fft=True) + Time2Vec + 3-way Gate

Strict Preservation Rules:
  - Never modifies baseline scripts, processed datasets, disk caches, Stage 1-3 files, or checkpoints.
  - Writes each experiment exclusively to `results/stage4_ablation/<exp_folder>/`.
  - Never touches test steps 40-49 during Stage 4.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from causal_hgnn_data import (
    CAUSAL_TX_FEATURE_DIM,
    CAUSAL_WALLET_DIM,
    CausalGraphBuilder,
    DEFAULT_STEP_CACHE_DIR,
    compute_cache_fingerprint,
)
from causal_temp_freq_model import CausalTempFreqHGNN
from eval_causal_hgnn import (
    RESULT_DIR,
    evaluate_per_step_metrics,
    get_memory_mb,
    select_best_threshold,
)
from hgnn_model import build_hgnn_model
from train_causal_hgnn import (
    BinaryFocalLossSum,
    compute_split_target_counts,
    set_seed,
)

STAGE4_ROOT = RESULT_DIR / "stage4_ablation"

EXPERIMENTS: Dict[str, dict] = {
    "E0": {
        "folder": "E0_baseline",
        "label": "E0: Baseline AdaptiveRelationHGNN",
        "model_class": "AdaptiveRelationHGNN",
        "freq_mode": None,
        "use_time_encoder": False,
    },
    "E1": {
        "folder": "E1_raw_time2vec_2way",
        "label": "E1: Raw + Time2Vec (2-way Gate)",
        "model_class": "CausalTempFreqHGNN",
        "freq_mode": "none",
        "use_time_encoder": True,
    },
    "E2": {
        "folder": "E2_fixed_haar_time2vec_3way",
        "label": "E2: Fixed Haar + Time2Vec (3-way Gate)",
        "model_class": "CausalTempFreqHGNN",
        "freq_mode": "fixed_haar",
        "use_time_encoder": True,
    },
    "E3": {
        "folder": "E3_adaptive_mlp_time2vec_3way",
        "label": "E3: Adaptive MLP + Time2Vec (3-way Gate)",
        "model_class": "CausalTempFreqHGNN",
        "freq_mode": "adaptive_mlp",
        "use_time_encoder": True,
    },
    "E4": {
        "folder": "E4_adaptive_fft_time2vec_3way",
        "label": "E4: Adaptive FFT + Time2Vec (3-way Gate)",
        "model_class": "CausalTempFreqHGNN",
        "freq_mode": "adaptive_fft",
        "use_time_encoder": True,
    },
}


def build_experiment_model(exp_key: str, edge_types: list, args: argparse.Namespace) -> torch.nn.Module:
    spec = EXPERIMENTS[exp_key]
    if spec["model_class"] == "AdaptiveRelationHGNN":
        return build_hgnn_model(
            tx_in_channels=CAUSAL_TX_FEATURE_DIM,
            wallet_in_channels=CAUSAL_WALLET_DIM,
            edge_types=edge_types,
            model_type="adaptive_hgnn",
            hidden_channels=args.hidden_channels,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    return CausalTempFreqHGNN(
        tx_in_channels=CAUSAL_TX_FEATURE_DIM,
        wallet_in_channels=CAUSAL_WALLET_DIM,
        edge_types=edge_types,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        dropout=args.dropout,
        freq_mode=spec["freq_mode"],
        use_time_encoder=spec["use_time_encoder"],
        time_dim=args.time_dim,
        num_spectral_bands=args.num_spectral_bands,
    )


def forward_model(
    model: torch.nn.Module,
    data,
    step: int,
) -> torch.Tensor:
    if isinstance(model, CausalTempFreqHGNN):
        return model(
            data.x_dict,
            data.edge_index_dict,
            tx_time_step=data["transaction"].time_step,
            current_step=step,
        )
    return model(data.x_dict, data.edge_index_dict)


def run_validation(
    model: torch.nn.Module,
    builder: CausalGraphBuilder,
    cache_fp: str,
    criterion_sum: torch.nn.Module,
    verify_graphs: bool,
) -> dict:
    """Strict validation inference over cached steps 30..39 (NEVER touches steps 40..49)."""
    model.eval()
    val_loss_sum = 0.0
    val_samples = 0
    all_y_true: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    all_gidx: List[np.ndarray] = []
    all_steps: List[np.ndarray] = []
    per_step_meta: List[dict] = []

    with torch.no_grad():
        for step in range(30, 40):
            s_t0 = time.time()
            data = builder.load_cached_step_graph(
                step=step,
                cache_dir=DEFAULT_STEP_CACHE_DIR,
                expected_fingerprint=cache_fp,
                compact_wallets=True,
                verify=verify_graphs,
            )
            tx = data["transaction"]
            target_mask = tx.target_known_mask
            assert torch.all(tx.time_step[target_mask] == step)
            assert torch.all(~tx.is_history_tx[target_mask])
            assert torch.all(tx.known_mask[target_mask])
            assert torch.all(tx.val_mask[target_mask])

            logits = forward_model(model, data, step)
            tgt_logits = logits[target_mask]
            tgt_y = tx.binary_y[target_mask].numpy().astype(np.int64)
            tgt_probs = torch.sigmoid(tgt_logits).numpy().astype(np.float32)
            tgt_gidx = tx.global_index[target_mask].numpy().astype(np.int64)

            step_loss = float(criterion_sum(tgt_logits, torch.from_numpy(tgt_y).float()).item())
            val_loss_sum += step_loss
            val_samples += len(tgt_y)

            all_y_true.append(tgt_y)
            all_probs.append(tgt_probs)
            all_gidx.append(tgt_gidx)
            all_steps.append(np.full(len(tgt_y), step, dtype=np.int64))

            rss, peak = get_memory_mb()
            per_step_meta.append({
                "step": int(step),
                "n_graph_tx": int(tx.num_nodes),
                "n_graph_wallets": int(data["wallet"].num_nodes),
                "n_target_known": int(len(tgt_y)),
                "n_illicit": int((tgt_y == 1).sum()),
                "n_licit": int((tgt_y == 0).sum()),
                "inference_time_s": round(time.time() - s_t0, 3),
                "rss_mb": round(rss, 1),
                "peak_mb": round(peak, 1),
            })
            del data, tx, logits, tgt_logits

    gc.collect()
    assert val_samples == 8999, f"Expected 8999 validation targets, got {val_samples}"

    y_true_cat = np.concatenate(all_y_true)
    probs_cat = np.concatenate(all_probs)
    gidx_cat = np.concatenate(all_gidx)
    steps_cat = np.concatenate(all_steps)

    return {
        "y_true": y_true_cat,
        "probs": probs_cat,
        "global_tx_indices": gidx_cat,
        "tx_ids": builder.tx_ids[gidx_cat],
        "time_steps": steps_cat,
        "mean_loss": val_loss_sum / float(val_samples),
        "val_pr_auc": float(average_precision_score(y_true_cat, probs_cat)),
        "val_roc_auc": float(roc_auc_score(y_true_cat, probs_cat)),
        "per_step_meta": per_step_meta,
    }


def run_single_experiment(exp_key: str, args: argparse.Namespace) -> dict:
    spec = EXPERIMENTS[exp_key]
    exp_dir = STAGE4_ROOT / spec["folder"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_path = exp_dir / "train_log.txt"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(msg + "\n")

    # Do not wipe existing log if resuming
    if not (args.resume and (exp_dir / "resume_state.pt").exists()):
        with open(log_path, "w", encoding="utf-8") as lf:
            lf.write("")

    set_seed(args.seed)
    builder = CausalGraphBuilder()
    cache_fp = compute_cache_fingerprint(compact_wallets=True)
    split_counts = compute_split_target_counts(builder)
    assert split_counts == {"train": 26381, "val": 8999, "test": 11184}
    total_train_targets = split_counts["train"]

    probe = builder.load_cached_step_graph(
        step=2, cache_dir=DEFAULT_STEP_CACHE_DIR, expected_fingerprint=cache_fp, verify=False
    )
    edge_types = list(probe.edge_types)
    del probe
    gc.collect()

    model = build_experiment_model(exp_key, edge_types, args)
    n_params = sum(p.numel() for p in model.parameters())
    criterion_sum = BinaryFocalLossSum(alpha=args.focal_alpha, gamma=args.focal_gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config_payload = {
        "experiment": exp_key,
        "label": spec["label"],
        "model_class": spec["model_class"],
        "freq_mode": spec["freq_mode"],
        "use_time_encoder": spec["use_time_encoder"],
        "tx_in_channels": CAUSAL_TX_FEATURE_DIM,
        "wallet_in_channels": CAUSAL_WALLET_DIM,
        "hidden_channels": args.hidden_channels,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "time_dim": args.time_dim,
        "num_spectral_bands": args.num_spectral_bands,
        "loss": f"BinaryFocalLossSum(alpha={args.focal_alpha}, gamma={args.focal_gamma})",
        "optimizer": f"AdamW(lr={args.lr}, weight_decay={args.weight_decay})",
        "grad_clip": args.grad_clip,
        "epochs": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "train_steps": "1-29",
        "val_steps": "30-39",
        "test_steps_touched": False,
        "cache_fingerprint": cache_fp,
        "num_parameters": n_params,
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "device": "cpu",
            "torch_num_threads": torch.get_num_threads(),
        },
    }
    with open(exp_dir / "config.json", "w") as f:
        json.dump(config_payload, f, indent=4)

    best_val_pr_auc = -1.0
    best_epoch = 0
    patience_counter = 0
    best_state = None
    history: List[dict] = []

    total_train_duration_s = 0.0
    total_val_duration_s = 0.0
    prev_peak_mb = 0.0
    start_epoch = 1
    ckpt_path = exp_dir / "best_model.pt"
    resume_path = exp_dir / "resume_state.pt"
    history_path = exp_dir / "history.csv"

    if args.resume and resume_path.exists():
        import random as py_random
        r_blob = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(r_blob["model_state"])
        optimizer.load_state_dict(r_blob["optimizer_state"])
        best_state = r_blob["best_state"]
        best_val_pr_auc = float(r_blob["best_val_pr_auc"])
        best_epoch = int(r_blob["best_epoch"])
        patience_counter = int(r_blob["patience_counter"])
        total_train_duration_s = float(r_blob["total_train_duration_s"])
        total_val_duration_s = float(r_blob["total_val_duration_s"])
        prev_peak_mb = float(r_blob.get("peak_memory_mb", 0.0))
        history = list(r_blob["history"])
        start_epoch = int(r_blob["epoch"]) + 1
        py_random.setstate(r_blob["py_rng"])
        np.random.set_state(r_blob["np_rng"])
        torch.set_rng_state(r_blob["torch_rng"])
        log(f"Resumed {exp_key} cleanly from epoch {start_epoch - 1} (best_epoch={best_epoch}, best_val_pr_auc={best_val_pr_auc:.4f})")
        del r_blob

    if start_epoch == 1:
        with open(log_path, "w", encoding="utf-8") as lf:
            lf.write("")
        log("=" * 84)
        log(f"STAGE 4 ABLATION {exp_key}: {spec['label']} (seed={args.seed})")
        log(f"Params={n_params:,} | MaxEpochs={args.epochs} | Patience={args.patience} | Output={exp_dir}")
        log("=" * 84)

    for epoch in range(start_epoch, args.epochs + 1):
        verify_ep = (epoch == 1)

        # ---- Train (steps 1..29) ----
        t_tr0 = time.time()
        model.train()
        optimizer.zero_grad()
        train_loss_sum = 0.0
        seen_targets = 0

        for step in range(1, 30):
            data = builder.load_cached_step_graph(
                step=step,
                cache_dir=DEFAULT_STEP_CACHE_DIR,
                expected_fingerprint=cache_fp,
                compact_wallets=True,
                verify=verify_ep,
            )
            tx = data["transaction"]
            target_mask = tx.target_known_mask
            n_tgt = int(target_mask.sum())
            if n_tgt > 0:
                if verify_ep:
                    assert torch.all(tx.time_step[target_mask] == step)
                    assert torch.all(~tx.is_history_tx[target_mask])
                    assert torch.all(tx.known_mask[target_mask])
                    assert torch.all(tx.train_mask[target_mask])
                y_t = tx.binary_y[target_mask].float()
                logits = forward_model(model, data, step)
                step_loss_sum = criterion_sum(logits[target_mask], y_t)
                train_loss_sum += float(step_loss_sum.item())
                seen_targets += n_tgt
                (step_loss_sum / float(total_train_targets)).backward()
                del logits, step_loss_sum, y_t
            del data, tx, target_mask

        gc.collect()
        assert seen_targets == total_train_targets
        pre_clip_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        optimizer.step()
        ep_train_s = time.time() - t_tr0
        total_train_duration_s += ep_train_s
        train_loss = train_loss_sum / float(total_train_targets)

        # ---- Validate (steps 30..39) ----
        t_val0 = time.time()
        val_out = run_validation(
            model=model,
            builder=builder,
            cache_fp=cache_fp,
            criterion_sum=criterion_sum,
            verify_graphs=verify_ep,
        )
        ep_val_s = time.time() - t_val0
        total_val_duration_s += ep_val_s

        val_loss = float(val_out["mean_loss"])
        val_pr_auc = float(val_out["val_pr_auc"])
        val_roc_auc = float(val_out["val_roc_auc"])
        rss, peak = get_memory_mb()

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_pr_auc": round(val_pr_auc, 6),
            "val_roc_auc": round(val_roc_auc, 6),
            "pre_clip_grad_norm": round(pre_clip_norm, 6),
            "train_time_s": round(ep_train_s, 2),
            "val_time_s": round(ep_val_s, 2),
            "epoch_time_s": round(ep_train_s + ep_val_s, 2),
            "rss_mb": round(rss, 1),
            "peak_mb": round(peak, 1),
        }
        if hasattr(model, "get_modality_weights"):
            mw = model.get_modality_weights()
            if mw is not None:
                for mk, mv in mw.items():
                    row[f"gate_{mk}"] = round(mv, 5)
        rel_w = model.get_relation_weights()
        for l_name, dst_dict in rel_w.items():
            for dst_t, rel_map in dst_dict.items():
                for rk, rv in rel_map.items():
                    row[f"rw_{l_name}_{dst_t}_{rk}"] = round(rv, 5)
        history.append(row)

        improved = val_pr_auc > best_val_pr_auc
        if improved:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, ckpt_path)
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 5 == 0 or improved or epoch == args.epochs:
            star = " *" if improved else ""
            gate_str = ""
            if hasattr(model, "get_modality_weights") and model.get_modality_weights() is not None:
                mw = model.get_modality_weights()
                gate_str = " | Gate(" + ", ".join(f"{k}={v:.3f}" for k, v in mw.items()) + ")"
            log(
                f"Ep {epoch:03d} | TrLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | "
                f"ValPR={val_pr_auc:.4f} | ValROC={val_roc_auc:.4f} | "
                f"Tr={ep_train_s:.1f}s Val={ep_val_s:.1f}s | Peak={peak:.0f}MB{gate_str}{star}"
            )

        del val_out
        # Persist incremental history & crash-safe resume checkpoint after every epoch
        import random as py_random
        pd.DataFrame(history).to_csv(history_path, index=False)
        torch.save(
            {
                "epoch": epoch,
                "best_val_pr_auc": best_val_pr_auc,
                "best_epoch": best_epoch,
                "patience_counter": patience_counter,
                "total_train_duration_s": total_train_duration_s,
                "total_val_duration_s": total_val_duration_s,
                "peak_memory_mb": max(prev_peak_mb, peak),
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_state": best_state,
                "py_rng": py_random.getstate(),
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "history": history,
            },
            resume_path,
        )
        if patience_counter >= args.patience:
            log(f"Early stopping triggered at epoch {epoch} (best_epoch={best_epoch}, best_val_pr_auc={best_val_pr_auc:.4f}).")
            break

    # Restore best checkpoint & evaluate validation threshold + per-step metrics
    model.load_state_dict(best_state)
    best_rel_weights = model.get_relation_weights()
    final_val_out = run_validation(
        model=model,
        builder=builder,
        cache_fp=cache_fp,
        criterion_sum=criterion_sum,
        verify_graphs=True,
    )
    best_mod_weights = (
        model.get_modality_weights() if hasattr(model, "get_modality_weights") else None
    )
    best_thr, best_val_f1 = select_best_threshold(final_val_out["y_true"], final_val_out["probs"])
    val_pooled, val_per_step = evaluate_per_step_metrics(final_val_out, best_thr)
    final_rss, final_peak = get_memory_mb()
    final_peak = max(prev_peak_mb, final_peak)

    pd.DataFrame(history).to_csv(history_path, index=False)
    np.savez_compressed(
        exp_dir / "val_predictions.npz",
        val_y_true=final_val_out["y_true"],
        val_probs=final_val_out["probs"],
        val_global_tx_indices=final_val_out["global_tx_indices"],
        val_tx_ids=final_val_out["tx_ids"],
        val_time_step=final_val_out["time_steps"],
        threshold=np.array([best_thr], dtype=np.float32),
    )

    metrics_payload = {
        "experiment": exp_key,
        "label": spec["label"],
        "model_class": spec["model_class"],
        "freq_mode": spec["freq_mode"],
        "use_time_encoder": spec["use_time_encoder"],
        "seed": args.seed,
        "num_parameters": n_params,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "total_train_duration_s": round(total_train_duration_s, 2),
        "total_val_duration_s": round(total_val_duration_s, 2),
        "total_duration_s": round(total_train_duration_s + total_val_duration_s, 2),
        "avg_train_epoch_s": round(total_train_duration_s / len(history), 2),
        "avg_val_epoch_s": round(total_val_duration_s / len(history), 2),
        "peak_memory_mb": round(final_peak, 2),
        "final_rss_mb": round(final_rss, 2),
        "threshold": float(best_thr),
        "best_val_pr_auc": float(val_pooled["PR-AUC"]),
        "val_roc_auc": float(val_pooled["ROC-AUC"]),
        "val_precision": float(val_pooled["Precision"]),
        "val_recall": float(val_pooled["Recall"]),
        "val_f1": float(val_pooled["F1"]),
        "confusion_matrix": val_pooled["Confusion Matrix"],
        "validation_pooled": val_pooled,
        "validation_per_step": val_per_step,
        "relation_weights": best_rel_weights,
        "modality_weights_val_step39": best_mod_weights,
        "test_steps_evaluated": False,
    }
    with open(exp_dir / "metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=4)

    log("-" * 84)
    log(
        f"FINISHED {exp_key} | BestEp={best_epoch}/{len(history)} | ValPR={val_pooled['PR-AUC']:.4f} | "
        f"ValROC={val_pooled['ROC-AUC']:.4f} | Thr={best_thr:.2f} | "
        f"Prec={val_pooled['Precision']:.4f} | Rec={val_pooled['Recall']:.4f} | F1={val_pooled['F1']:.4f}"
    )
    log(
        f"CM={val_pooled['Confusion Matrix']} | Train={total_train_duration_s:.1f}s | "
        f"Val={total_val_duration_s:.1f}s | PeakRAM={final_peak:.1f}MB"
    )
    assert compute_cache_fingerprint(compact_wallets=True) == cache_fp
    return metrics_payload


def summarize_stage4() -> None:
    """Consolidate E0-E4 seed-42 results and generate convergence & comparison plots."""
    STAGE4_ROOT.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    histories: Dict[str, pd.DataFrame] = {}

    for exp_key, spec in EXPERIMENTS.items():
        exp_dir = STAGE4_ROOT / spec["folder"]
        m_path = exp_dir / "metrics.json"
        h_path = exp_dir / "history.csv"
        if not m_path.exists():
            raise FileNotFoundError(f"Missing {m_path}. Complete all E0-E4 experiments first.")
        with open(m_path) as f:
            m = json.load(f)
        rows.append({
            "Experiment": exp_key,
            "Label": m["label"],
            "Params": m["num_parameters"],
            "Best_Epoch": m["best_epoch"],
            "Epochs_Run": m["epochs_run"],
            "Train_Time_s": m["total_train_duration_s"],
            "Val_Time_s": m["total_val_duration_s"],
            "Peak_RAM_MB": m["peak_memory_mb"],
            "Threshold": m["threshold"],
            "Val_PR_AUC": m["best_val_pr_auc"],
            "Val_ROC_AUC": m["val_roc_auc"],
            "Val_Precision": m["val_precision"],
            "Val_Recall": m["val_recall"],
            "Val_F1": m["val_f1"],
            "Confusion_Matrix": json.dumps(m["confusion_matrix"]),
        })
        histories[exp_key] = pd.read_csv(h_path)

    df = pd.DataFrame(rows)
    df.to_csv(STAGE4_ROOT / "stage4_seed42_comparison.csv", index=False)
    with open(STAGE4_ROOT / "stage4_seed42_comparison.json", "w") as f:
        json.dump(rows, f, indent=4)

    # 1. Convergence Curves Plot
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    colors = {"E0": "#4C72B0", "E1": "#DD8452", "E2": "#55A868", "E3": "#8172B3", "E4": "#C44E52"}
    for exp_key, hdf in histories.items():
        lbl = EXPERIMENTS[exp_key]["label"]
        c = colors[exp_key]
        axes[0, 0].plot(hdf["epoch"], hdf["train_loss"], label=lbl, color=c, linewidth=1.8)
        axes[0, 1].plot(hdf["epoch"], hdf["val_loss"], label=lbl, color=c, linewidth=1.8)
        axes[1, 0].plot(hdf["epoch"], hdf["val_pr_auc"], label=lbl, color=c, linewidth=1.8)
        axes[1, 1].plot(hdf["epoch"], hdf["val_roc_auc"], label=lbl, color=c, linewidth=1.8)

    titles = ["Training Loss (Steps 1–29)", "Validation Loss (Steps 30–39)", "Validation PR-AUC", "Validation ROC-AUC"]
    ylabels = ["Focal Loss", "Focal Loss", "PR-AUC", "ROC-AUC"]
    for ax, title, yl in zip(axes.flat, titles, ylabels):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(yl)
        ax.grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Stage 4 Causal Ablations — Convergence Curves (Seed 42)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(STAGE4_ROOT / "stage4_convergence_curves.png")
    plt.close(fig)

    # 2. Bar Comparison Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    x = np.arange(len(df))
    w = 0.26
    axes[0].bar(x - w / 2, df["Val_PR_AUC"], width=w, label="Val PR-AUC", color="#4C72B0")
    axes[0].bar(x + w / 2, df["Val_ROC_AUC"], width=w, label="Val ROC-AUC", color="#55A868")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["Experiment"])
    axes[0].set_ylim(0.7, 1.0)
    axes[0].set_title("Validation Ranking Metrics (30–39)", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w, df["Val_Precision"], width=w, label="Precision", color="#8172B3")
    axes[1].bar(x, df["Val_Recall"], width=w, label="Recall", color="#DD8452")
    axes[1].bar(x + w, df["Val_F1"], width=w, label="F1", color="#C44E52")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["Experiment"])
    axes[1].set_ylim(0.5, 1.0)
    axes[1].set_title("Illicit Precision / Recall / F1", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    ax_t = axes[2]
    ax_m = ax_t.twinx()
    b1 = ax_t.bar(x - 0.18, df["Train_Time_s"] / 60.0, width=0.35, label="Train Time (min)", color="#4C72B0")
    b2 = ax_m.bar(x + 0.18, df["Peak_RAM_MB"], width=0.35, label="Peak RAM (MB)", color="#937860")
    ax_t.set_xticks(x)
    ax_t.set_xticklabels(df["Experiment"])
    ax_t.set_ylabel("Train Time (min)", color="#4C72B0")
    ax_m.set_ylabel("Peak RAM (MB)", color="#937860")
    ax_t.set_title("CPU Runtime & Peak RAM", fontweight="bold")
    ax_t.legend([b1, b2], ["Train Time (min)", "Peak RAM (MB)"], fontsize=8, loc="upper left")
    ax_t.grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 4 Causal Ablations — Validation Summary (Seed 42)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(STAGE4_ROOT / "stage4_ablation_metrics_comparison.png")
    plt.close(fig)

    print("\nSaved Stage 4 consolidated comparison and plots under:", STAGE4_ROOT)
    print(df.to_string(index=False))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 4 Controlled Ablation Runner.")
    p.add_argument("--experiment", type=str, choices=list(EXPERIMENTS.keys()), default="")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--time-dim", type=int, default=8)
    p.add_argument("--num-spectral-bands", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--focal-alpha", type=float, default=0.75)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--grad-clip", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--resume", action="store_true", help="Resume from per-epoch resume_state.pt if available.")
    return p.parse_args()


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="There exist node types.*representations do not get updated.*",
    )
    args = parse_args()
    if args.experiment:
        run_single_experiment(args.experiment, args)
    if args.summarize:
        summarize_stage4()
    if not args.experiment and not args.summarize:
        raise ValueError("Specify --experiment {E0..E4} or --summarize.")


if __name__ == "__main__":
    main()
