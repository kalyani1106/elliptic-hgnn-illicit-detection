"""
Live Checkpoint Inference Engine for Interactive Demonstration (Section F).

Strictly read-only:
  - Loads existing verified Stage 4 Seed-42 checkpoints (`best_model.pt`) and
    single cached validation step snapshots (`causal_step_30..39.pt`).
  - Never retrains on startup, never touches test steps 40-49, and releases each
    graph snapshot immediately after inference to keep RAM low.
  - Falls back cleanly to a clearly labelled illustrative demo mode if checkpoints
    or cached step graphs are missing.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_causal_wallet_features import CAUSAL_WALLET_COLUMNS, assemble_raw_causal_wallet_features
from causal_hgnn_data import CAUSAL_TX_FEATURE_DIM, CAUSAL_WALLET_DIM, DEFAULT_STEP_CACHE_DIR
from causal_temp_freq_model import CausalTempFreqHGNN
from hgnn_model import build_hgnn_model

from data_loader import EXPERIMENT_SPECS, RAW_DIR, STAGE4_DIR

CAUSAL_DIR = ROOT / "data" / "processed" / "causal_dataset"


def check_live_inference_ready(exp_key: str, step: int) -> Tuple[bool, str]:
    spec = EXPERIMENT_SPECS[exp_key]
    ckpt = STAGE4_DIR / spec["folder"] / "best_model.pt"
    metrics_p = STAGE4_DIR / spec["folder"] / "metrics.json"
    step_pt = DEFAULT_STEP_CACHE_DIR / f"causal_step_{int(step):02d}.pt"
    if not ckpt.exists():
        return False, f"Missing checkpoint: {ckpt.name}"
    if not metrics_p.exists():
        return False, f"Missing metrics.json: {metrics_p.name}"
    if not step_pt.exists():
        return False, f"Missing cached step graph: {step_pt.name}"
    return True, "OK"


def _load_step_graph_readonly(step: int):
    step_path = DEFAULT_STEP_CACHE_DIR / f"causal_step_{int(step):02d}.pt"
    blob = torch.load(step_path, map_location="cpu", weights_only=False)
    data = blob["data"]
    del blob
    return data


def _extract_raw_tx_ledger_summary(tx_id: str) -> Optional[dict]:
    """Read raw intrinsic attributes for a single transaction ID without loading all columns into cache."""
    raw_path = RAW_DIR / "txs_features.csv"
    if not raw_path.exists():
        return None
    cols = [
        "txId",
        "Time step",
        "in_txs_degree",
        "total_BTC",
        "fees",
        "size",
        "num_input_addresses",
        "num_output_addresses",
        "in_BTC_total",
        "out_BTC_total",
        "Local_feature_1",
        "Local_feature_2",
        "Local_feature_3",
        "Local_feature_4",
        "Local_feature_5",
    ]
    for chunk in pd.read_csv(raw_path, usecols=cols, dtype={"txId": str}, chunksize=50000):
        hit = chunk[chunk["txId"] == str(tx_id)]
        if len(hit) > 0:
            row = hit.iloc[0].to_dict()
            return row
    return None


def run_live_validation_inference(
    exp_key: str,
    tx_id: str,
    global_tx_idx: int,
    step: int,
) -> dict:
    """
    Execute genuine single-step `torch.no_grad()` forward inference using an
    existing verified Stage 4 checkpoint on validation step `step` (30..39).
    """
    ready, reason = check_live_inference_ready(exp_key, step)
    if not ready:
        return run_illustrative_demo_prediction(exp_key, tx_id, step, reason)

    spec = EXPERIMENT_SPECS[exp_key]
    exp_dir = STAGE4_DIR / spec["folder"]
    with open(exp_dir / "metrics.json", encoding="utf-8") as f:
        metrics_meta = json.load(f)
    threshold = float(metrics_meta["threshold"])

    data = _load_step_graph_readonly(step)
    edge_types = list(data.edge_types)

    if spec["model_class"] == "AdaptiveRelationHGNN":
        model = build_hgnn_model(
            tx_in_channels=CAUSAL_TX_FEATURE_DIM,
            wallet_in_channels=CAUSAL_WALLET_DIM,
            edge_types=edge_types,
            model_type="adaptive_hgnn",
            hidden_channels=64,
            num_layers=2,
            dropout=0.3,
        )
    else:
        model = CausalTempFreqHGNN(
            tx_in_channels=CAUSAL_TX_FEATURE_DIM,
            wallet_in_channels=CAUSAL_WALLET_DIM,
            edge_types=edge_types,
            hidden_channels=64,
            num_layers=2,
            dropout=0.3,
            freq_mode=spec["freq_mode"],
            use_time_encoder=spec["use_time_encoder"],
            time_dim=8,
            num_spectral_bands=2,
        )

    state = torch.load(exp_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    tx_node = data["transaction"]
    g_indices = tx_node.global_index.numpy()
    matches = np.flatnonzero(g_indices == int(global_tx_idx))
    if len(matches) != 1:
        del data, model, state
        gc.collect()
        return run_illustrative_demo_prediction(
            exp_key, tx_id, step, f"Transaction global index {global_tx_idx} not found at step {step}"
        )
    local_tx_idx = int(matches[0])
    assert int(tx_node.time_step[local_tx_idx].item()) == int(step)
    assert bool(tx_node.target_known_mask[local_tx_idx].item())

    node_gate_weights: Optional[Dict[str, float]] = None
    with torch.no_grad():
        if isinstance(model, CausalTempFreqHGNN):
            logits, gate_w = model(
                data.x_dict,
                data.edge_index_dict,
                tx_time_step=tx_node.time_step,
                current_step=int(step),
                return_gate_weights=True,
            )
            if gate_w is not None:
                gw_vals = gate_w[local_tx_idx].cpu().tolist()
                node_gate_weights = {
                    name: float(v)
                    for name, v in zip(model.active_branches, gw_vals)
                }
        else:
            logits = model(data.x_dict, data.edge_index_dict)

        tx_logit = float(logits[local_tx_idx].item())
        tx_prob = float(torch.sigmoid(logits[local_tx_idx]).item())

    pred_class = "Illicit" if tx_prob >= threshold else "Licit"
    true_y = int(tx_node.binary_y[local_tx_idx].item())
    true_class = "Illicit" if true_y == 1 else "Licit"
    norm_tx_feats = tx_node.x[local_tx_idx].numpy().astype(float)

    # Gather strictly causal 1-hop incoming wallet context for this target transaction
    ei_in = data[("wallet", "inputs_to", "transaction")].edge_index
    ei_out_rev = data[("wallet", "rev_outputs_to", "transaction")].edge_index
    in_wallets = ei_in[0, ei_in[1] == local_tx_idx].numpy().tolist() if ei_in.shape[1] > 0 else []
    out_wallets = ei_out_rev[0, ei_out_rev[1] == local_tx_idx].numpy().tolist() if ei_out_rev.shape[1] > 0 else []
    unique_local_wallets = sorted(set(in_wallets + out_wallets))

    wallet_rows: List[dict] = []
    if unique_local_wallets:
        w_global_ids = data["wallet"].global_index[unique_local_wallets].numpy()
        w_obs_mask = data["wallet"].observed_before_step[unique_local_wallets].numpy()

        tables = {
            "obs_after_step": np.load(CAUSAL_DIR / "causal_obs_after_step.npy", mmap_mode="r"),
            "obs_first_step": np.load(CAUSAL_DIR / "causal_obs_first_step.npy", mmap_mode="r"),
            "obs_static_raw": np.load(CAUSAL_DIR / "causal_obs_static_raw.npy", mmap_mode="r"),
            "lookup_before_step": np.load(CAUSAL_DIR / "causal_wallet_lookup_before_step.npy", mmap_mode="r"),
        }
        raw_w_27 = assemble_raw_causal_wallet_features(step=int(step), tables=tables, wallet_indices=w_global_ids)
        mappings = np.load(ROOT / "data" / "processed" / "node_mappings.npz", allow_pickle=True)
        wallet_id_strs = mappings["wallet_ids"].astype(str)

        for pos, lw in enumerate(unique_local_wallets[:15]):
            roles = []
            if lw in in_wallets:
                roles.append("Sender (inputs_to)")
            if lw in out_wallets:
                roles.append("Receiver (rev_outputs_to)")
            wallet_rows.append({
                "Wallet Address": str(wallet_id_strs[int(w_global_ids[pos])]),
                "Role in Tx": " & ".join(roles),
                "Prior History (< t)": "Observed" if bool(w_obs_mask[pos]) else "Unseen (0-vector)",
                "Past Txs (< t)": int(raw_w_27[pos, 1]),
                "Active Steps (< t)": int(raw_w_27[pos, 4]),
                "Steps Since Last Seen": int(raw_w_27[pos, 6]),
                "Cumul. BTC Assoc.": round(float(raw_w_27[pos, 8]), 4),
            })

    rel_weights = model.get_relation_weights()
    n_graph_tx = int(tx_node.num_nodes)
    n_graph_w = int(data["wallet"].num_nodes)

    del data, model, state, logits
    gc.collect()

    raw_ledger = _extract_raw_tx_ledger_summary(tx_id)

    return {
        "mode": "REAL_CHECKPOINT_INFERENCE",
        "experiment": exp_key,
        "model_label": spec["short_name"],
        "tx_id": str(tx_id),
        "global_tx_idx": int(global_tx_idx),
        "time_step": int(step),
        "n_graph_tx": n_graph_tx,
        "n_graph_wallets": n_graph_w,
        "logit": tx_logit,
        "probability_illicit": tx_prob,
        "probability_licit": 1.0 - tx_prob,
        "threshold": threshold,
        "predicted_class": pred_class,
        "true_class": true_class,
        "correct": pred_class == true_class,
        "node_gate_weights": node_gate_weights,
        "model_relation_weights": rel_weights,
        "norm_local93_preview": norm_tx_feats[:12],
        "norm_local93_l2": float(np.linalg.norm(norm_tx_feats)),
        "raw_ledger_summary": raw_ledger,
        "num_connected_wallets": len(unique_local_wallets),
        "num_wallets_with_prior_history": sum(1 for r in wallet_rows if r["Prior History (< t)"] == "Observed")
        if len(unique_local_wallets) <= 15
        else None,
        "wallet_context_df": pd.DataFrame(wallet_rows),
    }


def run_illustrative_demo_prediction(
    exp_key: str,
    tx_id: str,
    step: int,
    reason: str,
) -> dict:
    """Clearly labelled fallback demonstration mode when checkpoint/cache is absent."""
    return {
        "mode": "ILLUSTRATIVE_DEMO_MODE",
        "reason": reason,
        "experiment": exp_key,
        "model_label": EXPERIMENT_SPECS[exp_key]["short_name"],
        "tx_id": str(tx_id),
        "time_step": int(step),
        "probability_illicit": None,
        "threshold": None,
        "predicted_class": "Unavailable (Demo Fallback Only)",
        "true_class": "Unknown",
    }
