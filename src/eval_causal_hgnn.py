"""
Standalone per-step causal evaluation & inference module for Elliptic++ HGNN (Stage 8).

Evaluates a trained AdaptiveRelationHGNN checkpoint under the strict pre-step
causal protocol across time steps (default: val 30-39 for threshold confirmation,
test 40-49 for final out-of-sample evaluation), loading and releasing one step
graph at a time to keep RAM low.

Outputs pooled overall metrics, per-step metrics (steps 40-49), confusion matrices,
node/target counts, runtime, peak RAM, and prediction arrays containing original
transaction IDs and global node indices.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from causal_hgnn_data import (
    CAUSAL_TX_FEATURE_DIM,
    CAUSAL_WALLET_DIM,
    CausalGraphBuilder,
    DEFAULT_STEP_CACHE_DIR,
)
from hgnn_model import build_hgnn_model


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"


def get_memory_mb() -> Tuple[float, float]:
    info = psutil.Process(os.getpid()).memory_info()
    rss = info.rss / (1024 ** 2)
    peak = getattr(info, "peak_wset", info.rss) / (1024 ** 2)
    return float(rss), float(peak)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    """Compute classification metrics; handles edge cases safely."""
    preds = (probs >= threshold).astype(np.int64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    pr_auc = float(average_precision_score(y_true, probs)) if n_pos > 0 else float("nan")
    roc_auc = (
        float(roc_auc_score(y_true, probs)) if (n_pos > 0 and n_neg > 0) else float("nan")
    )
    return {
        "n_total": int(len(y_true)),
        "n_illicit": n_pos,
        "n_licit": n_neg,
        "PR-AUC": pr_auc,
        "ROC-AUC": roc_auc,
        "Precision": float(precision_score(y_true, preds, zero_division=0)),
        "Recall": float(recall_score(y_true, preds, zero_division=0)),
        "F1": float(f1_score(y_true, preds, zero_division=0)),
        "Confusion Matrix": confusion_matrix(y_true, preds, labels=[0, 1]).tolist(),
    }


def select_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    """Select threshold in [0.10, 0.99] (step 0.01) maximizing validation F1."""
    thresholds = [round(0.10 + 0.01 * i, 2) for i in range(90)]
    best_thr = 0.50
    best_f1 = -1.0
    for thr in thresholds:
        score = f1_score(y_true, (probs >= thr).astype(np.int64), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thr = thr
    return best_thr, best_f1


def run_per_step_inference(
    model: torch.nn.Module,
    builder: CausalGraphBuilder,
    steps: Iterable[int],
    split_name: str,
    criterion: Optional[torch.nn.Module] = None,
    verify_graphs: bool = True,
    cache_dir: Optional[Path] = None,
    cache_fingerprint: Optional[str] = None,
    max_cached_step: int = 39,
) -> Dict[str, object]:
    """
    Run strict causal inference one prediction step at a time over `steps`,
    evaluating ONLY `target_known_mask` transactions at each step and asserting
    zero historical/unknown label leakage. Releases each step graph immediately.
    """
    model.eval()
    expected_mask_attr = {
        "train": "train_mask",
        "val": "val_mask",
        "test": "test_mask",
    }[split_name]

    all_y_true: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    all_global_idx: List[np.ndarray] = []
    all_steps: List[np.ndarray] = []
    per_step_records: List[dict] = []

    loss_sum_total = 0.0
    n_samples_total = 0

    with torch.no_grad():
        for step in steps:
            t_step_start = time.time()
            if cache_dir is not None and int(step) <= max_cached_step:
                data = builder.load_cached_step_graph(
                    step=step,
                    cache_dir=cache_dir,
                    expected_fingerprint=cache_fingerprint,
                    compact_wallets=True,
                    verify=verify_graphs,
                )
            else:
                data = builder.build_step_graph(
                    step=step,
                    compact_wallets=True,
                    verify=verify_graphs,
                )
            tx = data["transaction"]
            target_mask = tx.target_known_mask

            # Split & causal mask integrity assertions
            split_mask = getattr(tx, expected_mask_attr)
            assert torch.all(tx.time_step[target_mask] == step), (
                f"Target mask contains non-step-{step} transactions!"
            )
            assert torch.all(~tx.is_history_tx[target_mask]), (
                f"Historical nodes included in target_known_mask at step {step}!"
            )
            assert torch.all(tx.known_mask[target_mask]), (
                f"Unknown-label nodes included in target_known_mask at step {step}!"
            )
            assert torch.all(split_mask[target_mask]), (
                f"Step {step} target mask mismatch with expected split '{split_name}'!"
            )

            logits = model(data.x_dict, data.edge_index_dict)
            target_logits = logits[target_mask]
            target_y = tx.binary_y[target_mask].numpy().astype(np.int64)
            target_probs = torch.sigmoid(target_logits).numpy().astype(np.float32)
            target_gidx = tx.global_index[target_mask].numpy().astype(np.int64)

            if criterion is not None:
                step_loss = float(criterion(target_logits, torch.from_numpy(target_y).float()).item())
                loss_sum_total += step_loss
            n_samples_total += len(target_y)

            all_y_true.append(target_y)
            all_probs.append(target_probs)
            all_global_idx.append(target_gidx)
            all_steps.append(np.full(len(target_y), step, dtype=np.int64))

            rss, peak = get_memory_mb()
            per_step_records.append({
                "step": int(step),
                "n_graph_tx": int(tx.num_nodes),
                "n_graph_wallets": int(data["wallet"].num_nodes),
                "n_target_known": int(len(target_y)),
                "n_illicit": int((target_y == 1).sum()),
                "n_licit": int((target_y == 0).sum()),
                "inference_time_s": round(time.time() - t_step_start, 3),
                "rss_mb": round(rss, 1),
                "peak_mb": round(peak, 1),
            })

            del data, tx, logits, target_logits

    gc.collect()

    y_true_cat = np.concatenate(all_y_true)
    probs_cat = np.concatenate(all_probs)
    gidx_cat = np.concatenate(all_global_idx)
    steps_cat = np.concatenate(all_steps)
    tx_ids_cat = builder.tx_ids[gidx_cat]

    mean_loss = float(loss_sum_total / max(n_samples_total, 1)) if criterion is not None else None
    return {
        "y_true": y_true_cat,
        "probs": probs_cat,
        "global_tx_indices": gidx_cat,
        "tx_ids": tx_ids_cat,
        "time_steps": steps_cat,
        "mean_loss": mean_loss,
        "per_step_meta": per_step_records,
    }


def evaluate_per_step_metrics(
    infer_out: Dict[str, object],
    threshold: float,
) -> Tuple[dict, List[dict]]:
    """Compute pooled overall metrics and per-step metric breakdown using fixed threshold."""
    y_true = infer_out["y_true"]
    probs = infer_out["probs"]
    steps = infer_out["time_steps"]

    pooled = compute_metrics(y_true, probs, threshold)
    per_step_results: List[dict] = []

    for meta in infer_out["per_step_meta"]:
        s = meta["step"]
        m = steps == s
        step_metrics = compute_metrics(y_true[m], probs[m], threshold)
        rec = {**meta, **step_metrics}
        per_step_results.append(rec)

    return pooled, per_step_results


def print_per_step_table(title: str, per_step_results: List[dict], pooled: dict) -> None:
    print(f"\n{title}")
    print("-" * 105)
    print(
        f"{'Step':>4} | {'Total':>6} | {'Ill':>4} | {'Lic':>5} | "
        f"{'PR-AUC':>7} | {'ROC-AUC':>7} | {'Prec':>7} | {'Rec':>7} | {'F1':>7} | {'CM [[TN,FP],[FN,TP]]'}"
    )
    print("-" * 105)
    for r in per_step_results:
        print(
            f"{r['step']:4d} | {r['n_total']:6d} | {r['n_illicit']:4d} | {r['n_licit']:5d} | "
            f"{r['PR-AUC']:7.4f} | {r['ROC-AUC']:7.4f} | {r['Precision']:7.4f} | "
            f"{r['Recall']:7.4f} | {r['F1']:7.4f} | {r['Confusion Matrix']}"
        )
    print("-" * 105)
    print(
        f"{'ALL':>4} | {pooled['n_total']:6d} | {pooled['n_illicit']:4d} | {pooled['n_licit']:5d} | "
        f"{pooled['PR-AUC']:7.4f} | {pooled['ROC-AUC']:7.4f} | {pooled['Precision']:7.4f} | "
        f"{pooled['Recall']:7.4f} | {pooled['F1']:7.4f} | {pooled['Confusion Matrix']}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved causal AdaptiveRelationHGNN checkpoint per time step."
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--results-json", type=str, default="")
    parser.add_argument("--threshold", type=float, default=-1.0)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--eval-val", action="store_true", help="Re-evaluate val (30-39) to derive threshold if --threshold < 0.")
    parser.add_argument("--output-prefix", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    builder = CausalGraphBuilder()
    sample_g = builder.build_step_graph(40, compact_wallets=True, verify=True)
    edge_types = list(sample_g.edge_types)
    del sample_g
    gc.collect()

    model = build_hgnn_model(
        tx_in_channels=CAUSAL_TX_FEATURE_DIM,
        wallet_in_channels=CAUSAL_WALLET_DIM,
        edge_types=edge_types,
        model_type="adaptive_hgnn",
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    # Determine threshold strictly from validation or provided validation results JSON
    threshold = args.threshold
    val_out = None
    val_pooled = None
    if args.eval_val or threshold < 0.0:
        if args.results_json and threshold < 0.0 and not args.eval_val:
            with open(args.results_json) as f:
                threshold = float(json.load(f)["threshold"])
        else:
            val_out = run_per_step_inference(
                model=model,
                builder=builder,
                steps=range(30, 40),
                split_name="val",
                verify_graphs=True,
            )
            threshold, _ = select_best_threshold(val_out["y_true"], val_out["probs"])
            val_pooled, _ = evaluate_per_step_metrics(val_out, threshold)

    t0 = time.time()
    test_out = run_per_step_inference(
        model=model,
        builder=builder,
        steps=range(40, 50),
        split_name="test",
        verify_graphs=True,
    )
    eval_time = time.time() - t0
    test_pooled, test_per_step = evaluate_per_step_metrics(test_out, threshold)
    rss, peak = get_memory_mb()

    print("=" * 80)
    print(f"STRICT CAUSAL PER-STEP EVALUATION ({ckpt_path.name})")
    print("=" * 80)
    print(f"Validation-selected threshold: {threshold:.2f}")
    if val_pooled is not None:
        print(f"Validation pooled (30-39): {val_pooled}")
    print_per_step_table("PER-STEP CAUSAL TEST METRICS (STEPS 40-49)", test_per_step, test_pooled)
    print(f"\nEvaluation time: {eval_time:.2f} s | RSS={rss:.1f} MB | Peak={peak:.1f} MB")

    if args.output_prefix:
        prefix = RESULT_DIR / args.output_prefix
        pred_file = Path(f"{prefix}_eval_predictions.npz")
        np.savez_compressed(
            pred_file,
            test_y_true=test_out["y_true"],
            test_probs=test_out["probs"],
            test_global_tx_indices=test_out["global_tx_indices"],
            test_tx_ids=test_out["tx_ids"],
            test_time_step=test_out["time_steps"],
            threshold=np.array([threshold], dtype=np.float32),
        )
        json_file = Path(f"{prefix}_eval_results.json")
        with open(json_file, "w") as f:
            json.dump(
                {
                    "checkpoint": str(ckpt_path),
                    "threshold": threshold,
                    "eval_time_s": round(eval_time, 2),
                    "peak_memory_mb": round(peak, 2),
                    "validation_pooled": val_pooled,
                    "test_pooled": test_pooled,
                    "test_per_step": test_per_step,
                },
                f,
                indent=4,
            )
        print(f"Saved causal evaluation outputs: {pred_file} & {json_file}")


if __name__ == "__main__":
    main()
