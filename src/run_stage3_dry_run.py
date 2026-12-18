"""
Stage 3: Controlled One-Epoch Dry Run & Full-Epoch Reproducibility Benchmark
for CausalTempFreqHGNN (adaptive_fft + Time2Vec + 3-way normalized gated fusion).

Strict preservation rules:
  - Reuses CausalGraphBuilder, cached steps 1-39, BinaryFocalLossSum, AdamW,
    gradient clipping, and validation evaluation helpers without modifying any
    baseline files, datasets, checkpoints, or existing results.
  - Evaluates strictly on training steps 1-29 and validation steps 30-39.
    Test steps 40-49 are NEVER loaded or evaluated.
  - Saves all Stage 3 artifacts exclusively under `results/stage3_dry_run/`.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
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
    print_per_step_table,
    select_best_threshold,
)
from train_causal_hgnn import (
    BinaryFocalLossSum,
    compute_split_target_counts,
    set_seed,
)

STAGE3_DIR = RESULT_DIR / "stage3_dry_run"
BASELINE_DRYRUN_JSON = (
    RESULT_DIR / "causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e1_opt_dryrun_results.json"
)


def max_state_dict_diff(sd_a: Dict[str, torch.Tensor], sd_b: Dict[str, torch.Tensor]) -> float:
    max_d = 0.0
    for k in sd_a.keys():
        d = float((sd_a[k].float() - sd_b[k].float()).abs().max().item())
        if d > max_d:
            max_d = d
    return max_d


def run_single_epoch_dry_run(
    builder: CausalGraphBuilder,
    cache_fp: str,
    edge_types: list,
    total_train_targets: int,
    seed: int = 42,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
    grad_clip: float = 2.0,
) -> dict:
    """Execute exactly ONE epoch (steps 1-29) + validation (steps 30-39)."""
    set_seed(seed)

    model = CausalTempFreqHGNN(
        tx_in_channels=CAUSAL_TX_FEATURE_DIM,
        wallet_in_channels=CAUSAL_WALLET_DIM,
        edge_types=edge_types,
        hidden_channels=64,
        num_layers=2,
        dropout=dropout,
        freq_mode="adaptive_fft",
        use_time_encoder=True,
        time_dim=8,
    )
    init_state = copy.deepcopy(model.state_dict())
    n_params = sum(p.numel() for p in model.parameters())

    criterion_sum = BinaryFocalLossSum(alpha=focal_alpha, gamma=focal_gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # ------------------------------------------------------------------
    # 1. Training: strictly steps 1..29 (one epoch, full-split gradient accum)
    # ------------------------------------------------------------------
    model.train()
    optimizer.zero_grad()

    train_loss_sum = 0.0
    seen_train_targets = 0
    nan_or_inf_losses = 0
    step_times: List[float] = []

    train_t0 = time.time()
    for step in range(1, 30):
        s_t0 = time.time()
        data = builder.load_cached_step_graph(
            step=step,
            cache_dir=DEFAULT_STEP_CACHE_DIR,
            expected_fingerprint=cache_fp,
            compact_wallets=True,
            verify=True,
        )
        tx = data["transaction"]
        target_mask = tx.target_known_mask
        n_tgt = int(target_mask.sum())

        if n_tgt > 0:
            assert torch.all(tx.time_step[target_mask] == step)
            assert torch.all(~tx.is_history_tx[target_mask])
            assert torch.all(tx.known_mask[target_mask])
            assert torch.all(tx.train_mask[target_mask])
            y_t = tx.binary_y[target_mask].float()
            assert torch.all((y_t == 0.0) | (y_t == 1.0))

            logits = model(
                data.x_dict,
                data.edge_index_dict,
                tx_time_step=tx.time_step,
                current_step=step,
            )
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError(f"Non-finite logits encountered during training step {step}.")

            step_loss_sum = criterion_sum(logits[target_mask], y_t)
            if not bool(torch.isfinite(step_loss_sum)):
                nan_or_inf_losses += 1
                raise RuntimeError(f"Non-finite loss encountered during training step {step}.")

            train_loss_sum += float(step_loss_sum.item())
            seen_train_targets += n_tgt
            (step_loss_sum / float(total_train_targets)).backward()
            del logits, step_loss_sum, y_t

        step_times.append(time.time() - s_t0)
        del data, tx, target_mask

    gc.collect()
    assert seen_train_targets == total_train_targets, (
        f"Training target count mismatch: {seen_train_targets} vs {total_train_targets}"
    )

    # Check gradient finiteness before clipping
    nan_inf_grads: List[str] = []
    for name, p in model.named_parameters():
        if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
            nan_inf_grads.append(name)
    if nan_inf_grads:
        raise RuntimeError(f"Non-finite gradients detected: {nan_inf_grads}")

    pre_clip_grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
    if not np.isfinite(pre_clip_grad_norm):
        raise RuntimeError(f"Non-finite global gradient norm: {pre_clip_grad_norm}")

    optimizer.step()
    train_duration_s = time.time() - train_t0
    train_loss = train_loss_sum / float(total_train_targets)

    # Verify parameters remain finite post-step
    for name, p in model.named_parameters():
        if not bool(torch.isfinite(p).all()):
            raise RuntimeError(f"Parameter became non-finite after optimizer.step(): {name}")

    final_state = copy.deepcopy(model.state_dict())
    train_rss_mb, train_peak_mb = get_memory_mb()

    # ------------------------------------------------------------------
    # 2. Validation: strictly steps 30..39 (NEVER touch test steps 40..49)
    # ------------------------------------------------------------------
    model.eval()
    val_loss_sum = 0.0
    val_samples = 0
    all_y_true: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    all_gidx: List[np.ndarray] = []
    all_steps: List[np.ndarray] = []
    per_step_meta: List[dict] = []

    val_t0 = time.time()
    with torch.no_grad():
        for step in range(30, 40):
            vs_t0 = time.time()
            data = builder.load_cached_step_graph(
                step=step,
                cache_dir=DEFAULT_STEP_CACHE_DIR,
                expected_fingerprint=cache_fp,
                compact_wallets=True,
                verify=True,
            )
            tx = data["transaction"]
            target_mask = tx.target_known_mask
            assert torch.all(tx.time_step[target_mask] == step)
            assert torch.all(~tx.is_history_tx[target_mask])
            assert torch.all(tx.known_mask[target_mask])
            assert torch.all(tx.val_mask[target_mask])

            logits = model(
                data.x_dict,
                data.edge_index_dict,
                tx_time_step=tx.time_step,
                current_step=step,
            )
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError(f"Non-finite validation logits at step {step}.")

            tgt_logits = logits[target_mask]
            tgt_y = tx.binary_y[target_mask].numpy().astype(np.int64)
            tgt_probs = torch.sigmoid(tgt_logits).numpy().astype(np.float32)
            tgt_gidx = tx.global_index[target_mask].numpy().astype(np.int64)

            s_loss = float(criterion_sum(tgt_logits, torch.from_numpy(tgt_y).float()).item())
            val_loss_sum += s_loss
            val_samples += len(tgt_y)

            all_y_true.append(tgt_y)
            all_probs.append(tgt_probs)
            all_gidx.append(tgt_gidx)
            all_steps.append(np.full(len(tgt_y), step, dtype=np.int64))

            rss_s, peak_s = get_memory_mb()
            per_step_meta.append({
                "step": int(step),
                "n_graph_tx": int(tx.num_nodes),
                "n_graph_wallets": int(data["wallet"].num_nodes),
                "n_target_known": int(len(tgt_y)),
                "n_illicit": int((tgt_y == 1).sum()),
                "n_licit": int((tgt_y == 0).sum()),
                "inference_time_s": round(time.time() - vs_t0, 3),
                "rss_mb": round(rss_s, 1),
                "peak_mb": round(peak_s, 1),
            })
            del data, tx, logits, tgt_logits

    gc.collect()
    val_duration_s = time.time() - val_t0
    assert val_samples == 8999, f"Expected 8999 validation targets, got {val_samples}"

    val_out = {
        "y_true": np.concatenate(all_y_true),
        "probs": np.concatenate(all_probs),
        "global_tx_indices": np.concatenate(all_gidx),
        "tx_ids": builder.tx_ids[np.concatenate(all_gidx)],
        "time_steps": np.concatenate(all_steps),
        "mean_loss": val_loss_sum / float(val_samples),
        "per_step_meta": per_step_meta,
    }
    val_pr_auc = float(average_precision_score(val_out["y_true"], val_out["probs"]))
    val_roc_auc = float(roc_auc_score(val_out["y_true"], val_out["probs"]))
    best_thr, best_val_f1 = select_best_threshold(val_out["y_true"], val_out["probs"])
    val_pooled, val_per_step = evaluate_per_step_metrics(val_out, best_thr)
    val_pooled["PR-AUC"] = val_pr_auc
    val_pooled["ROC-AUC"] = val_roc_auc

    final_rss_mb, final_peak_mb = get_memory_mb()

    return {
        "num_parameters": n_params,
        "train_loss": float(train_loss),
        "val_loss": float(val_out["mean_loss"]),
        "threshold": float(best_thr),
        "val_pooled": val_pooled,
        "val_per_step": val_per_step,
        "train_duration_s": round(train_duration_s, 2),
        "val_duration_s": round(val_duration_s, 2),
        "total_duration_s": round(train_duration_s + val_duration_s, 2),
        "avg_time_per_train_step_s": round(float(np.mean(step_times)), 3),
        "train_graphs_processed": len(step_times),
        "val_graphs_processed": len(per_step_meta),
        "pre_clip_grad_norm": round(pre_clip_grad_norm, 6),
        "grad_clipped": pre_clip_grad_norm > grad_clip,
        "nan_or_inf_losses": nan_or_inf_losses,
        "nan_or_inf_grads": len(nan_inf_grads),
        "skipped_optimizer_steps": 0,
        "train_end_rss_mb": round(train_rss_mb, 2),
        "train_peak_mb": round(train_peak_mb, 2),
        "final_rss_mb": round(final_rss_mb, 2),
        "peak_working_set_mb": round(final_peak_mb, 2),
        "relation_weights": model.get_relation_weights(),
        "modality_weights": model.get_modality_weights(),
        "val_out": val_out,
        "init_state": init_state,
        "final_state": final_state,
    }


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="There exist node types.*representations do not get updated.*",
    )
    STAGE3_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print("STAGE 3: ONE-EPOCH DRY RUN & REPRODUCIBILITY BENCHMARK (CausalTempFreqHGNN)")
    print("=" * 84)
    print(
        f"Environment: Python {platform.python_version()} | PyTorch {torch.__version__} | "
        f"Device=CPU | torch.get_num_threads()={torch.get_num_threads()}"
    )

    builder = CausalGraphBuilder()
    cache_fp = compute_cache_fingerprint(compact_wallets=True)
    split_counts = compute_split_target_counts(builder)
    assert split_counts == {"train": 26381, "val": 8999, "test": 11184}, (
        f"Unexpected split counts: {split_counts}"
    )
    print(f"Cache fingerprint: {cache_fp[:16]}... | Split counts (train/val): 26381 / 8999 (test 40-49 unused)")

    probe = builder.load_cached_step_graph(
        step=2, cache_dir=DEFAULT_STEP_CACHE_DIR, expected_fingerprint=cache_fp, verify=False
    )
    edge_types = list(probe.edge_types)
    del probe
    gc.collect()

    print("\n--- Pass 1: CausalTempFreqHGNN (adaptive_fft, seed=42, 1 epoch) ---")
    pass1 = run_single_epoch_dry_run(
        builder=builder,
        cache_fp=cache_fp,
        edge_types=edge_types,
        total_train_targets=split_counts["train"],
        seed=42,
    )
    print(
        f"Pass 1 Complete | Train Loss={pass1['train_loss']:.4f} | Val Loss={pass1['val_loss']:.4f} | "
        f"Val PR-AUC={pass1['val_pooled']['PR-AUC']:.4f} | Val ROC-AUC={pass1['val_pooled']['ROC-AUC']:.4f}"
    )
    print(
        f"Pass 1 Threshold={pass1['threshold']:.2f} | Val Prec={pass1['val_pooled']['Precision']:.4f} | "
        f"Val Rec={pass1['val_pooled']['Recall']:.4f} | Val F1={pass1['val_pooled']['F1']:.4f} | "
        f"CM={pass1['val_pooled']['Confusion Matrix']}"
    )
    print(
        f"Pass 1 Timing: train={pass1['train_duration_s']}s ({pass1['avg_time_per_train_step_s']}s/step) | "
        f"val={pass1['val_duration_s']}s | total={pass1['total_duration_s']}s"
    )
    print(
        f"Pass 1 Grad/Mem: pre_clip_grad_norm={pass1['pre_clip_grad_norm']} (clipped={pass1['grad_clipped']}) | "
        f"final_RSS={pass1['final_rss_mb']} MB | Peak={pass1['peak_working_set_mb']} MB"
    )
    print(f"Pass 1 Modality gate weights (val step 39): {pass1['modality_weights']}")
    print_per_step_table("PASS 1 VALIDATION PER-STEP METRICS (STEPS 30-39)", pass1["val_per_step"], pass1["val_pooled"])

    print("\n--- Pass 2: Full-Epoch Reproducibility Verification (seed=42 reset, fresh model/optimizer) ---")
    pass2 = run_single_epoch_dry_run(
        builder=builder,
        cache_fp=cache_fp,
        edge_types=edge_types,
        total_train_targets=split_counts["train"],
        seed=42,
    )

    init_max_diff = max_state_dict_diff(pass1["init_state"], pass2["init_state"])
    final_max_diff = max_state_dict_diff(pass1["final_state"], pass2["final_state"])
    train_loss_diff = abs(pass1["train_loss"] - pass2["train_loss"])
    val_loss_diff = abs(pass1["val_loss"] - pass2["val_loss"])
    grad_norm_diff = abs(pass1["pre_clip_grad_norm"] - pass2["pre_clip_grad_norm"])
    val_probs_diff = float(np.max(np.abs(pass1["val_out"]["probs"] - pass2["val_out"]["probs"])))
    val_pr_auc_diff = abs(pass1["val_pooled"]["PR-AUC"] - pass2["val_pooled"]["PR-AUC"])
    val_f1_diff = abs(pass1["val_pooled"]["F1"] - pass2["val_pooled"]["F1"])
    thr_diff = abs(pass1["threshold"] - pass2["threshold"])

    repro_summary = {
        "init_weights_max_abs_diff": init_max_diff,
        "final_weights_max_abs_diff": final_max_diff,
        "train_loss_abs_diff": train_loss_diff,
        "val_loss_abs_diff": val_loss_diff,
        "pre_clip_grad_norm_abs_diff": grad_norm_diff,
        "val_probs_max_abs_diff": val_probs_diff,
        "val_pr_auc_abs_diff": val_pr_auc_diff,
        "val_f1_abs_diff": val_f1_diff,
        "threshold_abs_diff": thr_diff,
        "exact_bit_parity": bool(
            init_max_diff == 0.0 and final_max_diff == 0.0 and val_probs_diff == 0.0
        ),
    }
    print(f"Reproducibility Summary: {repro_summary}")

    baseline_ref = None
    if BASELINE_DRYRUN_JSON.exists():
        with open(BASELINE_DRYRUN_JSON) as f:
            b = json.load(f)
        baseline_ref = {
            "source_file": str(BASELINE_DRYRUN_JSON.relative_to(RESULT_DIR.parent)),
            "model": b["model"],
            "num_parameters": b["num_parameters"],
            "train_plus_val_time_s": b["total_train_time_s"],
            "peak_memory_mb": b["peak_memory_mb"],
            "threshold": b["threshold"],
            "validation_pooled": b["validation_pooled"],
        }

    # Save strictly validation-only predictions & JSON report in results/stage3_dry_run/
    np.savez_compressed(
        STAGE3_DIR / "stage3_dry_run_val_predictions.npz",
        val_y_true=pass1["val_out"]["y_true"],
        val_probs=pass1["val_out"]["probs"],
        val_global_tx_indices=pass1["val_out"]["global_tx_indices"],
        val_tx_ids=pass1["val_out"]["tx_ids"],
        val_time_step=pass1["val_out"]["time_steps"],
        threshold=np.array([pass1["threshold"]], dtype=np.float32),
    )

    def _strip_heavy(res: dict) -> dict:
        return {
            k: v
            for k, v in res.items()
            if k not in ("val_out", "init_state", "final_state")
        }

    report = {
        "stage": "stage3_one_epoch_dry_run",
        "model": "CausalTempFreqHGNN",
        "variant": "adaptive_fft",
        "config": {
            "hidden_channels": 64,
            "num_layers": 2,
            "dropout": 0.3,
            "time_dim": 8,
            "num_spectral_bands": 2,
            "loss": "BinaryFocalLossSum(alpha=0.75, gamma=2.0)",
            "optimizer": "AdamW(lr=0.001, weight_decay=0.0001)",
            "grad_clip": 2.0,
            "seed": 42,
            "train_steps": "1-29",
            "val_steps": "30-39",
            "test_steps_evaluated": False,
        },
        "device_info": {
            "device": "cpu",
            "pytorch_version": torch.__version__,
            "python_version": platform.python_version(),
            "torch_num_threads": torch.get_num_threads(),
        },
        "cache_fingerprint": cache_fp,
        "pass1": _strip_heavy(pass1),
        "pass2": _strip_heavy(pass2),
        "reproducibility": repro_summary,
        "baseline_reference": baseline_ref,
    }
    report_path = STAGE3_DIR / "stage3_dry_run_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    assert compute_cache_fingerprint(compact_wallets=True) == cache_fp
    print(f"\nSaved Stage 3 outputs exclusively under: {STAGE3_DIR}")
    print("=" * 84)


if __name__ == "__main__":
    main()
