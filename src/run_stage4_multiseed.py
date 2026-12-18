"""
Stage 4B: Multi-Seed Validation Orchestrator & 3-Seed Summary Generator.

Runs E0, E1, E2, and E4 with seeds 43 and 44 (8 experiments total), strictly
preserving all Seed-42 artifacts under `results/stage4_ablation/`, baseline
implementations, caches, datasets, and leaving test steps 40-49 untouched.

Features:
  - Spawns one isolated Python subprocess per (experiment, seed) so Windows
    Peak Working Set memory is measured cleanly per run without heap accumulation.
  - Skips runs that already have a completed `metrics.json`.
  - Enables crash-safe per-epoch `--resume` via `resume_state.pt` with exact
    Python/NumPy/PyTorch RNG-state preservation.
  - Consolidates Seeds 42 (from `results/stage4_ablation/`) + 43 & 44 (from
    `results/stage4_multiseed/`) into per-seed and Mean +/- Std tables.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage4_ablation as s4
from eval_causal_hgnn import RESULT_DIR

STAGE4_SEED42_ROOT = RESULT_DIR / "stage4_ablation"
MULTISEED_ROOT = RESULT_DIR / "stage4_multiseed"
TARGET_EXPERIMENTS = ["E0", "E1", "E2", "E4"]
ALL_SEEDS = [42, 43, 44]
NEW_SEEDS = [43, 44]


def run_worker(exp_key: str, seed: int, args: argparse.Namespace) -> None:
    import gc
    # Reclaim PyG HeteroData & autograd cycles eagerly between steps on 16 GB Windows
    gc.set_threshold(100, 5, 5)

    if exp_key not in TARGET_EXPERIMENTS:
        raise ValueError(f"Unsupported Stage 4B experiment: {exp_key}")

    orig_folder = s4.EXPERIMENTS[exp_key]["folder"]
    run_folder = f"{orig_folder}_seed{seed}"
    out_dir = MULTISEED_ROOT / run_folder
    metrics_path = out_dir / "metrics.json"

    if metrics_path.exists() and not args.force:
        print(f"[SKIP] {exp_key} seed={seed} already completed at {metrics_path}", flush=True)
        return

    # Redirect Stage 4 output root & folder strictly inside this isolated subprocess
    s4.STAGE4_ROOT = MULTISEED_ROOT
    s4.EXPERIMENTS[exp_key]["folder"] = run_folder

    worker_args = argparse.Namespace(
        experiment=exp_key,
        summarize=False,
        seed=seed,
        hidden_channels=64,
        num_layers=2,
        dropout=0.3,
        time_dim=8,
        num_spectral_bands=2,
        lr=1e-3,
        weight_decay=1e-4,
        focal_alpha=0.75,
        focal_gamma=2.0,
        grad_clip=2.0,
        epochs=120,
        patience=20,
        resume=True,
    )
    s4.run_single_experiment(exp_key, worker_args)


def orchestrate_runs(experiments: List[str], seeds: List[int], force: bool = False) -> None:
    MULTISEED_ROOT.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    python_exe = sys.executable

    for exp_key in experiments:
        orig_folder = s4.EXPERIMENTS[exp_key]["folder"]
        for seed in seeds:
            run_folder = f"{orig_folder}_seed{seed}"
            metrics_path = MULTISEED_ROOT / run_folder / "metrics.json"
            if metrics_path.exists() and not force:
                print(f"[SKIP] {exp_key} seed={seed} already complete ({metrics_path}).", flush=True)
                continue

            print("\n" + "=" * 84, flush=True)
            print(f"[LAUNCH] Stage 4B Subprocess: {exp_key} | Seed={seed} -> {MULTISEED_ROOT / run_folder}", flush=True)
            print("=" * 84, flush=True)
            cmd = [
                python_exe,
                "-u",
                str(script_path),
                "--worker",
                "--experiment",
                exp_key,
                "--seed",
                str(seed),
            ]
            if force:
                cmd.append("--force")
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Subprocess failed for {exp_key} seed={seed} with exit code {proc.returncode}"
                )


def load_run_metrics(exp_key: str, seed: int) -> dict:
    folder = s4.EXPERIMENTS[exp_key]["folder"]
    if seed == 42:
        m_path = STAGE4_SEED42_ROOT / folder / "metrics.json"
    else:
        m_path = MULTISEED_ROOT / f"{folder}_seed{seed}" / "metrics.json"
    if not m_path.exists():
        raise FileNotFoundError(f"Missing metrics for {exp_key} seed={seed}: {m_path}")
    with open(m_path) as f:
        m = json.load(f)
    assert int(m["seed"]) == seed, f"Seed mismatch in {m_path}: {m['seed']} vs {seed}"
    assert m.get("test_steps_evaluated") is False, f"Test leakage flag check failed in {m_path}"
    return m


def summarize_multiseed() -> None:
    MULTISEED_ROOT.mkdir(parents=True, exist_ok=True)
    seed_rows: List[dict] = []
    agg_rows: List[dict] = []

    metric_specs = [
        ("PR-AUC", "best_val_pr_auc", 4),
        ("ROC-AUC", "val_roc_auc", 4),
        ("Precision", "val_precision", 4),
        ("Recall", "val_recall", 4),
        ("F1", "val_f1", 4),
        ("Best_Epoch", "best_epoch", 2),
        ("Train_Time_s", "total_train_duration_s", 2),
        ("Peak_RAM_MB", "peak_memory_mb", 2),
    ]

    grouped: Dict[str, List[dict]] = {}
    for exp_key in TARGET_EXPERIMENTS:
        runs = [load_run_metrics(exp_key, seed) for seed in ALL_SEEDS]
        grouped[exp_key] = runs
        for m in runs:
            seed_rows.append({
                "Experiment": exp_key,
                "Label": m["label"],
                "Seed": m["seed"],
                "Params": m["num_parameters"],
                "Best_Epoch": m["best_epoch"],
                "Epochs_Run": m["epochs_run"],
                "Threshold": m["threshold"],
                "PR-AUC": m["best_val_pr_auc"],
                "ROC-AUC": m["val_roc_auc"],
                "Precision": m["val_precision"],
                "Recall": m["val_recall"],
                "F1": m["val_f1"],
                "Train_Time_s": m["total_train_duration_s"],
                "Val_Time_s": m["total_val_duration_s"],
                "Peak_RAM_MB": m["peak_memory_mb"],
                "Confusion_Matrix": json.dumps(m["confusion_matrix"]),
            })

        agg = {
            "Experiment": exp_key,
            "Label": runs[0]["label"],
            "Params": runs[0]["num_parameters"],
            "Seeds": "42,43,44",
        }
        for col, key, decimals in metric_specs:
            vals = np.array([float(r[key]) for r in runs], dtype=np.float64)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1))
            agg[f"{col}_seeds"] = [round(float(v), decimals) for v in vals]
            agg[f"{col}_mean"] = round(mean_v, decimals)
            agg[f"{col}_std_ddof1"] = round(std_v, decimals)
        agg_rows.append(agg)

    # Pairwise paired-by-seed comparisons
    comparisons = {}
    for name, exp_a, exp_b in [
        ("E1_vs_E0_temporal_encoding", "E1", "E0"),
        ("E2_vs_E1_fixed_haar", "E2", "E1"),
        ("E4_vs_E2_adaptive_fft_vs_fixed_haar", "E4", "E2"),
    ]:
        comp_entry = {}
        for col, key, _ in [
            ("PR-AUC", "best_val_pr_auc", 4),
            ("ROC-AUC", "val_roc_auc", 4),
            ("Precision", "val_precision", 4),
            ("Recall", "val_recall", 4),
            ("F1", "val_f1", 4),
        ]:
            diffs = [
                float(grouped[exp_a][i][key]) - float(grouped[exp_b][i][key])
                for i in range(len(ALL_SEEDS))
            ]
            comp_entry[col] = {
                "seed_diffs": {str(ALL_SEEDS[i]): round(diffs[i], 6) for i in range(len(ALL_SEEDS))},
                "mean_diff": round(float(np.mean(diffs)), 6),
                "std_diff_ddof1": round(float(np.std(diffs, ddof=1)), 6),
                "wins": int(sum(1 for d in diffs if d > 0)),
            }
        comparisons[name] = comp_entry

    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(MULTISEED_ROOT / "multiseed_per_run_validation.csv", index=False)

    agg_flat = []
    for a in agg_rows:
        flat = {"Experiment": a["Experiment"], "Label": a["Label"], "Params": a["Params"]}
        for col, _, _ in metric_specs:
            flat[f"{col}_mean"] = a[f"{col}_mean"]
            flat[f"{col}_std"] = a[f"{col}_std_ddof1"]
        agg_flat.append(flat)
    agg_df = pd.DataFrame(agg_flat)
    agg_df.to_csv(MULTISEED_ROOT / "multiseed_summary_mean_std.csv", index=False)

    with open(MULTISEED_ROOT / "multiseed_summary_report.json", "w") as f:
        json.dump(
            {
                "seeds": ALL_SEEDS,
                "std_convention": "sample std (ddof=1, n=3)",
                "test_steps_evaluated": False,
                "per_run": seed_rows,
                "aggregated_mean_std": agg_rows,
                "pairwise_comparisons": comparisons,
            },
            f,
            indent=4,
        )

    print("\n" + "=" * 96)
    print("STAGE 4B MULTI-SEED VALIDATION SUMMARY (SEEDS 42, 43, 44 | TEST 40-49 UNTOUCHED)")
    print("=" * 96)
    print("\n--- Per-Seed Runs ---")
    print(seed_df[["Experiment", "Seed", "Best_Epoch", "Threshold", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "Train_Time_s", "Peak_RAM_MB"]].to_string(index=False))
    print("\n--- Mean +/- Std (ddof=1, n=3) ---")
    print(agg_df.to_string(index=False))
    print("\n--- Pairwise Comparisons (Mean Delta +/- Std) ---")
    print(json.dumps(comparisons, indent=2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 4B Multi-Seed Validation Runner.")
    p.add_argument("--worker", action="store_true", help="Internal worker mode for single (exp, seed).")
    p.add_argument("--experiment", type=str, choices=TARGET_EXPERIMENTS, default="")
    p.add_argument("--experiments", nargs="+", choices=TARGET_EXPERIMENTS, default=TARGET_EXPERIMENTS)
    p.add_argument("--seeds", nargs="+", type=int, default=NEW_SEEDS)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--orchestrate", action="store_true", help="Run requested experiments/seeds sequentially via subprocesses.")
    p.add_argument("--summarize", action="store_true", help="Generate combined 3-seed comparison.")
    p.add_argument("--force", action="store_true", help="Re-run even if metrics.json exists.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker:
        if not args.experiment:
            raise ValueError("--experiment required in --worker mode.")
        run_worker(args.experiment, args.seed, args)
        return
    if args.orchestrate:
        exps = [args.experiment] if args.experiment else args.experiments
        orchestrate_runs(exps, args.seeds, force=args.force)
    if args.summarize:
        summarize_multiseed()
    if not (args.worker or args.orchestrate or args.summarize):
        raise ValueError("Specify --orchestrate, --summarize, or --worker.")


if __name__ == "__main__":
    main()
