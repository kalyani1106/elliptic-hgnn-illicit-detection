import argparse
import copy
import gc
import json
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from hgnn_data import FEATURE_VARIANTS, WALLET_FEATURE_DIM, load_temporal_hetero_snapshot
from hgnn_model import build_hgnn_model


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_memory_mb() -> tuple[float, float]:
    info = psutil.Process(os.getpid()).memory_info()
    rss = info.rss / (1024 ** 2)
    peak = getattr(info, "peak_wset", info.rss) / (1024 ** 2)
    return float(rss), float(peak)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(np.int64)
    return {
        "PR-AUC": float(average_precision_score(y_true, probs)),
        "ROC-AUC": float(roc_auc_score(y_true, probs)),
        "Precision": float(precision_score(y_true, preds, zero_division=0)),
        "Recall": float(recall_score(y_true, preds, zero_division=0)),
        "F1": float(f1_score(y_true, preds, zero_division=0)),
        "Confusion Matrix": confusion_matrix(y_true, preds).tolist(),
    }


def select_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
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


class BinaryFocalLoss(nn.Module):
    """
    Binary Focal Loss computed directly from raw logits (Lin et al., ICCV 2017):
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Uses unweighted binary_cross_entropy_with_logits internally so pos_weight
    is never applied alongside alpha (avoiding double imbalance correction).
    If alpha is None, alpha_t = 1.0 (pure hard-example focusing).
    """

    def __init__(
        self,
        alpha: float | None = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        if alpha is not None and not (0.0 <= alpha <= 1.0):
            raise ValueError(f"focal alpha must be in [0, 1] or None, got {alpha}.")
        if gamma < 0.0:
            raise ValueError(f"focal gamma must be >= 0, got {gamma}.")
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        loss = ((1.0 - pt) ** self.gamma) * bce

        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_criterion(
    loss_type: str,
    n_pos: int,
    n_neg: int,
    pos_weight_scale: float = 1.0,
    no_pos_weight: bool = False,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
) -> tuple[nn.Module, dict]:
    """Construct loss function without double-applying imbalance weighting."""
    if loss_type == "bce":
        if no_pos_weight:
            return nn.BCEWithLogitsLoss(), {"loss_type": "bce", "pos_weight": None}
        pw_val = (n_neg / max(n_pos, 1)) * pos_weight_scale
        pos_weight = torch.tensor([pw_val], dtype=torch.float32)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight), {
            "loss_type": "bce",
            "pos_weight": float(pw_val),
        }

    if loss_type == "focal":
        alpha = None if focal_alpha < 0 else float(focal_alpha)
        return BinaryFocalLoss(alpha=alpha, gamma=float(focal_gamma)), {
            "loss_type": "focal",
            "focal_alpha": alpha,
            "focal_gamma": float(focal_gamma),
            "pos_weight": None,
        }

    raise ValueError(f"Unsupported loss_type: '{loss_type}'.")


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    rel_lr_mult: float = 1.0,
) -> torch.optim.Optimizer:
    """
    Build AdamW optimizer with an optional learning-rate multiplier applied
    exclusively to adaptive relation-weight parameters ('rel_logits').
    """
    if rel_lr_mult <= 0.0:
        raise ValueError(f"rel_lr_mult must be > 0, got {rel_lr_mult}.")

    all_params = list(model.parameters())
    rel_params = [
        p for name, p in model.named_parameters() if "rel_logits" in name
    ]
    base_params = [
        p for name, p in model.named_parameters() if "rel_logits" not in name
    ]

    all_ids = [id(p) for p in base_params] + [id(p) for p in rel_params]
    if len(all_ids) != len(set(all_ids)) or len(all_ids) != len(all_params):
        raise RuntimeError("Optimizer parameter grouping contains duplicates or omissions.")

    if rel_lr_mult == 1.0 or not rel_params:
        return torch.optim.AdamW(all_params, lr=lr, weight_decay=weight_decay)

    return torch.optim.AdamW([
        {"params": base_params, "lr": lr, "weight_decay": weight_decay},
        {"params": rel_params, "lr": lr * rel_lr_mult, "weight_decay": weight_decay},
    ])


def apply_ablation_filters(
    data,
    relation_set: str = "all",
    zero_wallet_features: bool = False,
):
    """Apply relation-subset and wallet-feature ablations consistently to a snapshot."""
    allowed_rel_names = {
        "all": None,
        "tx_flow_only": {"transaction_flow", "rev_transaction_flow"},
        "tx_flow_plus_inputs": {
            "transaction_flow",
            "rev_transaction_flow",
            "inputs_to",
            "rev_inputs_to",
        },
        "tx_flow_plus_outputs": {
            "transaction_flow",
            "rev_transaction_flow",
            "outputs_to",
            "rev_outputs_to",
        },
    }
    if relation_set not in allowed_rel_names:
        raise ValueError(f"Unsupported relation_set: '{relation_set}'.")

    allowed = allowed_rel_names[relation_set]
    if allowed is not None:
        for et in list(data.edge_types):
            if et[1] not in allowed:
                del data[et]

    if zero_wallet_features:
        data["wallet"].x.zero_()

    return data


def build_default_run_name(args: argparse.Namespace) -> str:
    base = (
        f"hgnn_{args.model_type}_{args.feature_variant}"
        f"_h{args.hidden_channels}_l{args.num_layers}"
    )
    suffixes: list[str] = []
    if args.relation_set != "all":
        suffixes.append(args.relation_set)
    if args.zero_wallet_features:
        suffixes.append("zerow")
    if args.loss_type == "focal":
        suffixes.append(f"focal_a{args.focal_alpha}_g{args.focal_gamma}")
    else:
        if args.no_pos_weight:
            suffixes.append("nopw")
        elif args.pos_weight_scale != 1.0:
            suffixes.append(f"pw{args.pos_weight_scale}")

    if args.rel_lr_mult != 1.0:
        suffixes.append(f"rlr{args.rel_lr_mult}")
    if args.epochs != 100:
        suffixes.append(f"e{args.epochs}")
    elif args.patience != 15:
        suffixes.append(f"p{args.patience}")

    return f"{base}_{'_'.join(suffixes)}" if suffixes else base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Heterogeneous GNN on Elliptic++ temporal snapshots."
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="heterosage",
        choices=["heterosage", "adaptive_hgnn"],
    )
    parser.add_argument(
        "--feature-variant",
        type=str,
        default="full",
        choices=list(FEATURE_VARIANTS.keys()),
    )
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rel-lr-mult", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--hetero-aggr", type=str, default="sum", choices=["sum", "mean"])
    parser.add_argument("--sage-aggr", type=str, default="mean", choices=["mean", "sum", "max"])
    parser.add_argument("--loss-type", type=str, default="bce", choices=["bce", "focal"])
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--pos-weight-scale", type=float, default=1.0)
    parser.add_argument("--no-pos-weight", action="store_true")
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--no-skip-input", action="store_true")
    parser.add_argument("--no-reverse-edges", action="store_true")
    parser.add_argument("--undirected-tx-flow", action="store_true")
    parser.add_argument(
        "--relation-set",
        type=str,
        default="all",
        choices=["all", "tx_flow_only", "tx_flow_plus_inputs", "tx_flow_plus_outputs"],
    )
    parser.add_argument("--zero-wallet-features", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    warnings.filterwarnings(
        "ignore",
        message="There exist node types.*representations do not get updated.*",
    )

    run_name = args.run_name.strip() or build_default_run_name(args)

    print("=" * 70)
    print(f"TRAINING HETEROGENEOUS GNN: {run_name}")
    print("=" * 70)
    print(f"Config: {vars(args)}")

    # ------------------------------------------------------------------
    # 1. Load training (step 29) and validation (step 39) snapshots
    # ------------------------------------------------------------------
    t_load = time.time()
    train_data = load_temporal_hetero_snapshot(
        step=29,
        feature_variant=args.feature_variant,
        include_reverse_edges=not args.no_reverse_edges,
        undirected_tx_flow=args.undirected_tx_flow,
        compact_wallets=True,
        verify=True,
    )
    apply_ablation_filters(
        train_data,
        relation_set=args.relation_set,
        zero_wallet_features=args.zero_wallet_features,
    )
    val_data = load_temporal_hetero_snapshot(
        step=39,
        feature_variant=args.feature_variant,
        include_reverse_edges=not args.no_reverse_edges,
        undirected_tx_flow=args.undirected_tx_flow,
        compact_wallets=True,
        verify=True,
    )
    apply_ablation_filters(
        val_data,
        relation_set=args.relation_set,
        zero_wallet_features=args.zero_wallet_features,
    )
    print(f"Active edge types: {list(train_data.edge_types)} | zero_wallet_features={args.zero_wallet_features}")
    rss, peak = get_memory_mb()
    print(
        f"Loaded train (step 29) & val (step 39) in {time.time() - t_load:.2f} s | "
        f"RSS={rss:.1f} MB | Peak={peak:.1f} MB"
    )

    train_tx = train_data["transaction"]
    val_tx = val_data["transaction"]

    train_mask = train_tx.train_mask
    val_mask = val_tx.val_mask

    y_train = train_tx.binary_y[train_mask].float()
    y_val_tensor = val_tx.binary_y[val_mask].float()
    y_val_np = y_val_tensor.numpy().astype(np.int64)

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    print(
        f"Train samples: {len(y_train)} (Illicit={n_pos}, Licit={n_neg}, "
        f"Prevalence={100.0 * n_pos / len(y_train):.2f}%)"
    )
    print(
        f"Val samples:   {len(y_val_np)} (Illicit={int((y_val_np == 1).sum())}, "
        f"Licit={int((y_val_np == 0).sum())}, "
        f"Prevalence={100.0 * (y_val_np == 1).mean():.2f}%)"
    )

    criterion, loss_info = build_criterion(
        loss_type=args.loss_type,
        n_pos=n_pos,
        n_neg=n_neg,
        pos_weight_scale=args.pos_weight_scale,
        no_pos_weight=args.no_pos_weight,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
    )
    if args.loss_type == "focal" and not args.no_pos_weight:
        print(
            "Note: pos_weight is ignored when --loss-type focal is selected; "
            f"Focal Loss uses alpha={loss_info['focal_alpha']}, gamma={loss_info['focal_gamma']}."
        )
    else:
        print(f"Loss configuration: {loss_info}")

    # ------------------------------------------------------------------
    # 2. Initialize model & optimizer
    # ------------------------------------------------------------------
    model = build_hgnn_model(
        tx_in_channels=FEATURE_VARIANTS[args.feature_variant],
        wallet_in_channels=WALLET_FEATURE_DIM,
        edge_types=list(train_data.edge_types),
        model_type=args.model_type,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        dropout=args.dropout,
        hetero_aggr=args.hetero_aggr,
        sage_aggr=args.sage_aggr,
        use_residual=not args.no_residual,
        use_skip_input=not args.no_skip_input,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = build_optimizer(
        model=model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        rel_lr_mult=args.rel_lr_mult,
    )
    if len(optimizer.param_groups) > 1:
        print(
            f"Optimizer param groups: base={len(optimizer.param_groups[0]['params'])} "
            f"(lr={optimizer.param_groups[0]['lr']}), "
            f"rel_logits={len(optimizer.param_groups[1]['params'])} "
            f"(lr={optimizer.param_groups[1]['lr']})"
        )

    # ------------------------------------------------------------------
    # 3. Training & validation loop with early stopping on Val PR-AUC
    # ------------------------------------------------------------------
    best_val_pr_auc = -1.0
    best_epoch = 0
    patience_counter = 0
    best_state = None
    history = []

    checkpoint_path = MODEL_DIR / f"{run_name}_best.pt"
    train_start = time.time()

    print("\nStarting training...\n")
    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()

        model.train()
        optimizer.zero_grad()
        logits = model(train_data.x_dict, train_data.edge_index_dict)
        train_loss = criterion(logits[train_mask], y_train)
        train_loss.backward()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_data.x_dict, val_data.edge_index_dict)
            val_loss = criterion(val_logits[val_mask], y_val_tensor)
            val_probs = torch.sigmoid(val_logits[val_mask]).numpy()

        val_pr_auc = float(average_precision_score(y_val_np, val_probs))
        val_roc_auc = float(roc_auc_score(y_val_np, val_probs))
        ep_time = time.time() - ep_start
        rss, peak = get_memory_mb()

        row = {
            "epoch": epoch,
            "train_loss": float(train_loss.item()),
            "val_loss": float(val_loss.item()),
            "val_pr_auc": val_pr_auc,
            "val_roc_auc": val_roc_auc,
            "epoch_time_s": float(ep_time),
            "rss_mb": rss,
            "peak_mb": peak,
        }

        rel_weights = (
            model.get_relation_weights()
            if hasattr(model, "get_relation_weights")
            else None
        )
        if rel_weights is not None:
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
            torch.save(best_state, checkpoint_path)
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 5 == 0 or improved:
            marker = " *" if improved else ""
            print(
                f"Epoch {epoch:03d} | "
                f"Train Loss: {train_loss.item():.4f} | "
                f"Val Loss: {val_loss.item():.4f} | "
                f"Val PR-AUC: {val_pr_auc:.4f} | "
                f"Val ROC-AUC: {val_roc_auc:.4f} | "
                f"Time: {ep_time:.2f}s{marker}"
            )
            if rel_weights is not None:
                for layer_name, dst_dict in rel_weights.items():
                    for dst_type, rel_map in dst_dict.items():
                        formatted = ", ".join(
                            f"{k.split('->')[1]}={v:.3f}"
                            for k, v in rel_map.items()
                        )
                        print(f"    [{layer_name} -> {dst_type}] {formatted}")

        if patience_counter >= args.patience:
            print(f"\nEarly stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
            break

    total_train_time = time.time() - train_start

    # Save training history
    history_path = RESULT_DIR / f"{run_name}_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)

    # ------------------------------------------------------------------
    # 4. Validation evaluation & threshold selection (validation only)
    # ------------------------------------------------------------------
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(val_data.x_dict, val_data.edge_index_dict)
        val_probs = torch.sigmoid(val_logits[val_mask]).numpy()

    best_threshold, best_val_f1 = select_best_threshold(y_val_np, val_probs)
    val_metrics = compute_metrics(y_val_np, val_probs, best_threshold)

    best_rel_weights = (
        model.get_relation_weights()
        if hasattr(model, "get_relation_weights")
        else None
    )

    print("\n" + "-" * 70)
    print(f"BEST EPOCH: {best_epoch} | BEST VAL PR-AUC: {best_val_pr_auc:.4f}")
    print(f"SELECTED VALIDATION THRESHOLD: {best_threshold:.2f} (Val F1: {best_val_f1:.4f})")
    print("VALIDATION METRICS:")
    for k, v in val_metrics.items():
        print(f"  {k}: {v}")
    if best_rel_weights is not None:
        print("BEST CHECKPOINT LEARNED RELATION WEIGHTS:")
        for layer_name, dst_dict in best_rel_weights.items():
            for dst_type, rel_map in dst_dict.items():
                print(f"  {layer_name} -> {dst_type}: {rel_map}")

    # Release train and validation graphs before loading test graph (step 49)
    del train_data, val_data, train_tx, val_tx, train_mask, val_mask
    del y_train, y_val_tensor, val_logits
    gc.collect()

    # ------------------------------------------------------------------
    # 5. Test evaluation on step 49
    # ------------------------------------------------------------------
    test_data = load_temporal_hetero_snapshot(
        step=49,
        feature_variant=args.feature_variant,
        include_reverse_edges=not args.no_reverse_edges,
        undirected_tx_flow=args.undirected_tx_flow,
        compact_wallets=True,
        verify=True,
    )
    apply_ablation_filters(
        test_data,
        relation_set=args.relation_set,
        zero_wallet_features=args.zero_wallet_features,
    )
    test_tx = test_data["transaction"]
    test_mask = test_tx.test_mask
    y_test_np = test_tx.binary_y[test_mask].numpy().astype(np.int64)

    with torch.no_grad():
        test_logits = model(test_data.x_dict, test_data.edge_index_dict)
        test_probs = torch.sigmoid(test_logits[test_mask]).numpy()

    test_metrics = compute_metrics(y_test_np, test_probs, best_threshold)
    rss, peak = get_memory_mb()

    print("\n" + "=" * 70)
    print(f"FINAL TEST RESULTS ({run_name})")
    print("=" * 70)
    print(
        f"Test set size: {len(y_test_np)} "
        f"(Illicit={int((y_test_np == 1).sum())}, Licit={int((y_test_np == 0).sum())}, "
        f"Prevalence={100.0 * (y_test_np == 1).mean():.2f}%)"
    )
    print(f"Classification threshold (from validation): {best_threshold:.2f}")
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")
    print(f"Total training time: {total_train_time:.1f} s | Peak Working Set: {peak:.1f} MB")

    # Save predictions for plotting & error analysis
    pred_path = RESULT_DIR / f"{run_name}_predictions.npz"
    np.savez_compressed(
        pred_path,
        val_y_true=y_val_np,
        val_probs=val_probs.astype(np.float32),
        test_y_true=y_test_np,
        test_probs=test_probs.astype(np.float32),
        test_global_tx_indices=test_tx.global_index[test_mask].numpy(),
        test_time_step=test_tx.time_step[test_mask].numpy(),
        threshold=np.array([best_threshold], dtype=np.float32),
    )

    # Save structured summary JSON
    model_display_name = (
        "AdaptiveRelationHGNN"
        if args.model_type == "adaptive_hgnn"
        else "HeteroSAGE"
    )
    summary = {
        "run_name": run_name,
        "model": model_display_name,
        "config": vars(args),
        "loss_info": loss_info,
        "num_parameters": n_params,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "total_train_time_s": round(total_train_time, 2),
        "peak_memory_mb": round(peak, 2),
        "threshold": best_threshold,
        "test_distribution": {
            "total": int(len(y_test_np)),
            "illicit": int((y_test_np == 1).sum()),
            "licit": int((y_test_np == 0).sum()),
        },
        "validation": val_metrics,
        "test": test_metrics,
        "relation_weights": best_rel_weights,
    }
    results_path = RESULT_DIR / f"{run_name}_results.json"
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=4)

    print("\nSaved artifacts:")
    print(f"  Checkpoint:  {checkpoint_path}")
    print(f"  History CSV: {history_path}")
    print(f"  Predictions: {pred_path}")
    print(f"  Summary:     {results_path}")


if __name__ == "__main__":
    main()
