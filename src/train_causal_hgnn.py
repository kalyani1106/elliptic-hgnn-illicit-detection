"""
Strictly causal per-step training and evaluation pipeline for AdaptiveRelationHGNN (Stage 7).

Protocol:
  - Training steps:   1..29 (26,381 known-label target transactions)
  - Validation steps: 30..39 (8,999 known-label target transactions)
  - Test steps:       40..49 (11,184 known-label target transactions)

Key guarantees:
  1. Loads ONE pre-step causal graph at a time (`t_prev < step` history + isolated
     step-`step` target transactions with incoming wallet links only) and releases
     it immediately to keep RAM low on 16 GB CPU environments.
  2. Loss is computed strictly on `target_known_mask` (`time_step == step` and known
     label in {0, 1}), accumulated across steps 1..29 and normalized by total training
     targets (26,381) so every training transaction has equal sample weight.
  3. Early stopping (Val PR-AUC) and threshold selection (Val F1 over [0.10, 0.99])
     use ONLY validation predictions (steps 30-39).
  4. Saves distinct causal artifacts without touching any existing benchmark outputs.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from causal_hgnn_data import (
    CAUSAL_TX_FEATURE_DIM,
    CAUSAL_WALLET_DIM,
    CausalGraphBuilder,
    DEFAULT_STEP_CACHE_DIR,
)
from eval_causal_hgnn import (
    MODEL_DIR,
    RESULT_DIR,
    evaluate_per_step_metrics,
    get_memory_mb,
    print_per_step_table,
    run_per_step_inference,
    select_best_threshold,
)
from hgnn_model import build_hgnn_model


class BinaryFocalLossSum(nn.Module):
    """Binary Focal Loss (Lin et al., ICCV 2017) returning summed loss over batch."""

    def __init__(self, alpha: float | None = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        loss = ((1.0 - pt) ** self.gamma) * bce
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
            loss = alpha_t * loss
        return loss.sum()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_split_target_counts(builder: CausalGraphBuilder) -> Dict[str, int]:
    tx_time = np.asarray(builder.tx_time)
    tx_labels = np.asarray(builder.tx_labels)
    known = (tx_labels == 1) | (tx_labels == 2)
    return {
        "train": int(((tx_time >= 1) & (tx_time <= 29) & known).sum()),
        "val": int(((tx_time >= 30) & (tx_time <= 39) & known).sum()),
        "test": int(((tx_time >= 40) & (tx_time <= 49) & known).sum()),
    }


def train_one_epoch_per_step(
    model: nn.Module,
    builder: CausalGraphBuilder,
    criterion_sum: nn.Module,
    optimizer: torch.optim.Optimizer,
    total_train_targets: int,
    grad_clip: float,
    verify_graphs: bool = True,
    cache_dir: Path | None = None,
    cache_fingerprint: str | None = None,
) -> float:
    """
    Accumulate exact sample-weighted gradients across prediction steps 1..29,
    holding at most one step graph in memory at any point.
    """
    model.train()
    optimizer.zero_grad()

    total_loss_sum = 0.0
    seen_targets = 0

    for step in range(1, 30):
        if cache_dir is not None:
            data = builder.load_cached_step_graph(
                step=step,
                cache_dir=cache_dir,
                expected_fingerprint=cache_fingerprint,
                compact_wallets=True,
                verify=verify_graphs,
            )
        else:
            data = builder.build_step_graph(step=step, compact_wallets=True, verify=verify_graphs)

        tx = data["transaction"]
        target_mask = tx.target_known_mask
        n_tgt = int(target_mask.sum())

        if n_tgt > 0:
            # Strict supervised-loss assertions
            assert torch.all(tx.time_step[target_mask] == step)
            assert torch.all(~tx.is_history_tx[target_mask])
            assert torch.all(tx.known_mask[target_mask])
            assert torch.all(tx.train_mask[target_mask])
            y_t = tx.binary_y[target_mask].float()
            assert torch.all((y_t == 0.0) | (y_t == 1.0))

            logits = model(data.x_dict, data.edge_index_dict)
            step_loss_sum = criterion_sum(logits[target_mask], y_t)
            total_loss_sum += float(step_loss_sum.item())
            seen_targets += n_tgt

            # Accumulate gradient scaled by total training targets so step == full-batch mean
            (step_loss_sum / float(total_train_targets)).backward()
            del logits, step_loss_sum, y_t

        del data, tx, target_mask

    gc.collect()

    assert seen_targets == total_train_targets, (
        f"Training target count mismatch: {seen_targets} vs {total_train_targets}."
    )

    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    return total_loss_sum / float(total_train_targets)


def run_training_pipeline(
    args: argparse.Namespace,
    builder: CausalGraphBuilder,
    save_artifacts: bool = True,
) -> dict:
    set_seed(args.seed)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    run_name = args.run_name.strip() or (
        f"causal_adaptive_hgnn_local_only_h{args.hidden_channels}_l{args.num_layers}"
        f"_focal_a{args.focal_alpha}_g{args.focal_gamma}_e{args.epochs}"
        + ("_dryrun" if args.dry_run else "")
    )

    split_counts = compute_split_target_counts(builder)
    assert split_counts == {"train": 26381, "val": 8999, "test": 11184}, (
        f"Unexpected supervised split counts: {split_counts}"
    )

    # Prepare optional per-step disk cache for steps 1..39
    cache_dir: Path | None = None
    cache_fp: str | None = None
    if not args.no_cache:
        cache_dir = Path(args.cache_dir) if args.cache_dir else DEFAULT_STEP_CACHE_DIR
        t_cache = time.time()
        cache_fp = builder.build_and_cache_steps(
            steps=range(1, 40),
            cache_dir=cache_dir,
            compact_wallets=True,
            force_rebuild=args.rebuild_cache,
        )
        print(
            f"Per-step disk cache ready (steps 1-39) at {cache_dir} "
            f"[fingerprint={cache_fp[:12]}...] in {time.time() - t_cache:.2f} s"
        )

    # Probe edge types from step 2 graph
    probe_g = (
        builder.load_cached_step_graph(2, cache_dir=cache_dir, expected_fingerprint=cache_fp, verify=True)
        if cache_dir is not None
        else builder.build_step_graph(2, compact_wallets=True, verify=True)
    )
    edge_types = list(probe_g.edge_types)
    del probe_g
    gc.collect()

    alpha = None if args.focal_alpha < 0 else float(args.focal_alpha)
    criterion_sum = BinaryFocalLossSum(alpha=alpha, gamma=float(args.focal_gamma))

    model = build_hgnn_model(
        tx_in_channels=CAUSAL_TX_FEATURE_DIM,
        wallet_in_channels=CAUSAL_WALLET_DIM,
        edge_types=edge_types,
        model_type="adaptive_hgnn",
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print("=" * 80)
    print(f"STRICT CAUSAL PER-STEP TRAINING: {run_name}")
    print("=" * 80)
    print(
        f"Model: AdaptiveRelationHGNN | Tx={CAUSAL_TX_FEATURE_DIM} (local_only) | "
        f"Wallet={CAUSAL_WALLET_DIM} (causal) | Params={n_params:,}"
    )
    print(f"Loss: BinaryFocalLoss(alpha={alpha}, gamma={args.focal_gamma}) | Seed={args.seed}")
    print(f"Strict split target counts: {split_counts}")

    checkpoint_path = MODEL_DIR / f"{run_name}_best.pt"
    best_val_pr_auc = -1.0
    best_epoch = 0
    patience_counter = 0
    best_state = None
    history: List[dict] = []

    train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        verify_ep = (epoch == 1)
        train_loss = train_one_epoch_per_step(
            model=model,
            builder=builder,
            criterion_sum=criterion_sum,
            optimizer=optimizer,
            total_train_targets=split_counts["train"],
            grad_clip=args.grad_clip,
            verify_graphs=verify_ep,
            cache_dir=cache_dir,
            cache_fingerprint=cache_fp,
        )

        val_out = run_per_step_inference(
            model=model,
            builder=builder,
            steps=range(30, 40),
            split_name="val",
            criterion=criterion_sum,
            verify_graphs=verify_ep,
            cache_dir=cache_dir,
            cache_fingerprint=cache_fp,
        )
        val_loss = float(val_out["mean_loss"])
        val_pr_auc = float(average_precision_score(val_out["y_true"], val_out["probs"]))
        val_roc_auc = float(roc_auc_score(val_out["y_true"], val_out["probs"]))
        ep_time = time.time() - ep_start
        rss, peak = get_memory_mb()

        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": val_loss,
            "val_pr_auc": val_pr_auc,
            "val_roc_auc": val_roc_auc,
            "epoch_time_s": round(ep_time, 2),
            "rss_mb": round(rss, 1),
            "peak_mb": round(peak, 1),
        }
        rel_weights = model.get_relation_weights()
        for layer_name, dst_dict in rel_weights.items():
            for dst_type, rel_map in dst_dict.items():
                for rel_name, w in rel_map.items():
                    row[f"rw_{layer_name}_{dst_type}_{rel_name}"] = w
        history.append(row)

        improved = val_pr_auc > best_val_pr_auc
        if improved:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
            if save_artifacts:
                torch.save(best_state, checkpoint_path)
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 5 == 0 or improved or epoch == args.epochs:
            marker = " *" if improved else ""
            print(
                f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val PR-AUC: {val_pr_auc:.4f} | Val ROC-AUC: {val_roc_auc:.4f} | "
                f"Time: {ep_time:.1f}s | RSS: {rss:.0f}MB | Peak: {peak:.0f}MB{marker}"
            )
            for layer_name, dst_dict in rel_weights.items():
                for dst_type, rel_map in dst_dict.items():
                    formatted = ", ".join(f"{k.split('->')[1]}={v:.3f}" for k, v in rel_map.items())
                    print(f"    [{layer_name} -> {dst_type}] {formatted}")

        if patience_counter >= args.patience:
            print(f"\nEarly stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
            break

    total_train_time = time.time() - train_start

    # Restore best checkpoint & select threshold strictly on validation (30-39)
    model.load_state_dict(best_state)
    best_rel_weights = model.get_relation_weights()

    val_out = run_per_step_inference(
        model=model,
        builder=builder,
        steps=range(30, 40),
        split_name="val",
        criterion=criterion_sum,
        verify_graphs=True,
        cache_dir=cache_dir,
        cache_fingerprint=cache_fp,
    )
    best_threshold, best_val_f1 = select_best_threshold(val_out["y_true"], val_out["probs"])
    val_pooled, val_per_step = evaluate_per_step_metrics(val_out, best_threshold)

    print("\n" + "-" * 80)
    print(f"BEST EPOCH: {best_epoch} | BEST VAL PR-AUC: {best_val_pr_auc:.4f}")
    print(f"SELECTED VALIDATION THRESHOLD: {best_threshold:.2f} (Val F1: {best_val_f1:.4f})")
    print(f"VALIDATION POOLED METRICS (30-39): {val_pooled}")

    # Test evaluation strictly per-step across steps 40-49
    t_test = time.time()
    test_out = run_per_step_inference(
        model=model,
        builder=builder,
        steps=range(40, 50),
        split_name="test",
        criterion=criterion_sum,
        verify_graphs=True,
    )
    test_eval_time = time.time() - t_test
    test_pooled, test_per_step = evaluate_per_step_metrics(test_out, best_threshold)
    rss, peak = get_memory_mb()

    print_per_step_table("PER-STEP CAUSAL TEST RESULTS (STEPS 40-49)", test_per_step, test_pooled)
    print(
        f"\nTrain time: {total_train_time:.2f} s | Test inference time: {test_eval_time:.2f} s | "
        f"RSS={rss:.1f} MB | Peak={peak:.1f} MB"
    )

    if save_artifacts:
        history_path = RESULT_DIR / f"{run_name}_history.csv"
        pd.DataFrame(history).to_csv(history_path, index=False)

        pred_path = RESULT_DIR / f"{run_name}_predictions.npz"
        np.savez_compressed(
            pred_path,
            val_y_true=val_out["y_true"],
            val_probs=val_out["probs"],
            val_global_tx_indices=val_out["global_tx_indices"],
            val_tx_ids=val_out["tx_ids"],
            val_time_step=val_out["time_steps"],
            test_y_true=test_out["y_true"],
            test_probs=test_out["probs"],
            test_global_tx_indices=test_out["global_tx_indices"],
            test_tx_ids=test_out["tx_ids"],
            test_time_step=test_out["time_steps"],
            threshold=np.array([best_threshold], dtype=np.float32),
        )

        summary = {
            "run_name": run_name,
            "protocol": "strict_pre_step_causal",
            "model": "AdaptiveRelationHGNN",
            "tx_feature_variant": "local_only",
            "tx_in_channels": CAUSAL_TX_FEATURE_DIM,
            "wallet_in_channels": CAUSAL_WALLET_DIM,
            "config": vars(args),
            "loss_info": {"loss_type": "focal", "focal_alpha": alpha, "focal_gamma": float(args.focal_gamma)},
            "num_parameters": n_params,
            "split_counts": split_counts,
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "total_train_time_s": round(total_train_time, 2),
            "test_eval_time_s": round(test_eval_time, 2),
            "peak_memory_mb": round(peak, 2),
            "threshold": best_threshold,
            "validation_pooled": val_pooled,
            "validation_per_step": val_per_step,
            "test_pooled": test_pooled,
            "test_per_step": test_per_step,
            "relation_weights": best_rel_weights,
        }
        results_path = RESULT_DIR / f"{run_name}_results.json"
        with open(results_path, "w") as f:
            json.dump(summary, f, indent=4)

        print("\nSaved causal artifacts:")
        print(f"  Checkpoint:  {checkpoint_path}")
        print(f"  History CSV: {history_path}")
        print(f"  Predictions: {pred_path}")
        print(f"  Summary:     {results_path}")

    return {
        "train_loss": history[-1]["train_loss"],
        "val_probs": val_out["probs"],
        "test_probs": test_out["probs"],
        "threshold": best_threshold,
        "val_pooled": val_pooled,
        "test_pooled": test_pooled,
        "peak_mb": peak,
        "train_time_s": total_train_time,
        "test_time_s": test_eval_time,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train & evaluate strictly causal per-step AdaptiveRelationHGNN."
    )
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--focal-alpha", type=float, default=0.75)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--dry-run", action="store_true", help="Run dry-run naming.")
    parser.add_argument("--verify-repro", action="store_true", help="Run a second identical pass in-memory to verify bit-for-bit reproducibility.")
    parser.add_argument("--no-cache", action="store_true", help="Disable per-step disk cache for steps 1-39 and rebuild on the fly every epoch.")
    parser.add_argument("--cache-dir", type=str, default="", help="Optional custom cache directory for steps 1-39.")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force rebuild of cached steps 1-39.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    warnings.filterwarnings(
        "ignore",
        message="There exist node types.*representations do not get updated.*",
    )

    builder = CausalGraphBuilder()
    run1 = run_training_pipeline(args, builder=builder, save_artifacts=True)

    if args.verify_repro:
        print("\n" + "=" * 80)
        print("REPRODUCIBILITY VERIFICATION PASS (Seed =", args.seed, ")")
        print("=" * 80)
        run2 = run_training_pipeline(args, builder=builder, save_artifacts=False)
        assert run1["train_loss"] == run2["train_loss"], (
            f"Train loss mismatch: {run1['train_loss']} vs {run2['train_loss']}"
        )
        assert run1["threshold"] == run2["threshold"], (
            f"Threshold mismatch: {run1['threshold']} vs {run2['threshold']}"
        )
        assert np.array_equal(run1["val_probs"], run2["val_probs"]), "Val probs differ across identical seed runs!"
        assert np.array_equal(run1["test_probs"], run2["test_probs"]), "Test probs differ across identical seed runs!"
        print("REPRODUCIBILITY PASSED: train_loss, threshold, val_probs, and test_probs are bit-for-bit identical!")


if __name__ == "__main__":
    main()
