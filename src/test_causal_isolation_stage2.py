"""
Stage 2: Strict Multi-Step Causal & Gradient Isolation Verification for CausalTempFreqHGNN.

Representative steps tested: [2, 10, 29, 30, 39] (from existing disk cache) and [49] (built in memory).
Zero writes to baseline code, caches, processed datasets, checkpoints, or results.

Verifies:
  1. Graph-level causal constraints across steps [2, 10, 29, 30, 39, 49].
  2. Target feature perturbation isolation & target label invariance across all 6 steps.
  3. Controlled gradient isolation:
     - Zero target_A -> target_B feature gradient.
     - Zero target -> layer-0 wallet representation gradient.
     - Non-zero historical -> wallet -> target causal path gradient.
     - Empirical structural proof explaining the 4 zero-gradient `tx_flow.lin_l` weights
       under 2-layer causal reachability (comparing 2-layer vs an in-memory 3-layer probe).
  4. Temporal encoder (`Module B`) lag == 0 for targets, lag >= 1 for history, rejection of
     future timestamps (`tx_time > current_step`), and invariance to simulated future timestamps.
"""

from __future__ import annotations

import gc
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_causal_wallet_features import (
    assemble_raw_causal_wallet_features,
    normalize_causal_wallet_features,
)
from causal_hgnn_data import (
    CAUSAL_TX_FEATURE_DIM,
    CAUSAL_WALLET_DIM,
    CausalGraphBuilder,
    DEFAULT_STEP_CACHE_DIR,
    compute_cache_fingerprint,
    verify_causal_step_graph,
)
from causal_temp_freq_model import CausalTempFreqHGNN
from verify_causal_graph import verify_two_hop_target_isolation

TEST_STEPS = [2, 10, 29, 30, 39, 49]
CACHED_MAX_STEP = 39


def get_memory_mb() -> tuple[float, float]:
    info = psutil.Process(os.getpid()).memory_info()
    return float(info.rss / (1024 ** 2)), float(getattr(info, "peak_wset", info.rss) / (1024 ** 2))


def load_or_build_step(builder: CausalGraphBuilder, step: int, cache_fp: str):
    if step <= CACHED_MAX_STEP:
        return builder.load_cached_step_graph(
            step=step,
            cache_dir=DEFAULT_STEP_CACHE_DIR,
            expected_fingerprint=cache_fp,
            compact_wallets=True,
            verify=True,
        )
    return builder.build_step_graph(step=step, compact_wallets=True, verify=True)


def verify_step_graph_causality(builder: CausalGraphBuilder, data, step: int) -> None:
    """Section 1: Verify strict pre-step graph invariants and wallet/label alignment."""
    verify_causal_step_graph(data)
    verify_two_hop_target_isolation(data)

    tx = data["transaction"]
    wallet = data["wallet"]
    tx_t = tx.time_step
    is_tgt = tx.is_target_step
    is_hist = tx.is_history_tx

    assert int(tx_t.max()) == step
    assert torch.all(tx_t[is_tgt] == step)
    assert torch.all(tx_t[is_hist] < step)
    assert torch.equal(is_tgt | is_hist, torch.ones_like(is_tgt))

    # Strict out-degree == 0 across all 6 relations for target transactions
    target_out_deg = torch.zeros(tx.num_nodes, dtype=torch.long)
    for et in data.edge_types:
        ei = data[et].edge_index
        src_t, rel, dst_t = et
        if ei.shape[1] > 0:
            if src_t == "transaction":
                target_out_deg.index_add_(0, ei[0], torch.ones(ei.shape[1], dtype=torch.long))
            if rel in ("transaction_flow", "rev_transaction_flow"):
                assert torch.all(tx_t[ei[0]] < step) and torch.all(tx_t[ei[1]] < step)
            if dst_t == "wallet" and src_t == "transaction":
                assert torch.all(tx_t[ei[0]] < step)
            if src_t == "wallet" and dst_t == "transaction":
                assert torch.all(tx_t[ei[1]] <= step)
    assert int(target_out_deg[is_tgt].max().item()) == 0

    # Strict pre-step wallet feature parity & lookup boundary check
    g_w = wallet.global_index.numpy()
    lookup_row = builder.causal_tables["lookup_before_step"][step - 1, g_w]
    valid_obs = lookup_row[lookup_row >= 0]
    if len(valid_obs) > 0:
        assert int(builder.causal_tables["obs_after_step"][valid_obs].max()) < step

    exp_w_raw = assemble_raw_causal_wallet_features(step, builder.causal_tables, wallet_indices=g_w)
    exp_w_norm = torch.from_numpy(normalize_causal_wallet_features(exp_w_raw, builder.wallet_scaler))
    assert torch.equal(wallet.x, exp_w_norm), f"Wallet causal feature mismatch at step {step}!"

    # Label exclusion from features
    assert tx.x.shape == (tx.num_nodes, CAUSAL_TX_FEATURE_DIM)
    assert wallet.x.shape == (wallet.num_nodes, CAUSAL_WALLET_DIM)
    assert torch.all(tx.binary_y[~tx.known_mask] == -1)


def run_step_isolation_suite(builder: CausalGraphBuilder, cache_fp: str) -> List[dict]:
    """Sections 1, 2, 3, and 4 across representative steps [2, 10, 29, 30, 39, 49]."""
    sample = load_or_build_step(builder, 2, cache_fp)
    edge_types = list(sample.edge_types)
    del sample
    gc.collect()

    torch.manual_seed(42)
    model = CausalTempFreqHGNN(
        tx_in_channels=CAUSAL_TX_FEATURE_DIM,
        wallet_in_channels=CAUSAL_WALLET_DIM,
        edge_types=edge_types,
        hidden_channels=64,
        num_layers=2,
        dropout=0.0,  # Deterministic evaluation & exact perturbation isolation
        freq_mode="adaptive_fft",
        use_time_encoder=True,
        time_dim=8,
    )

    records: List[dict] = []

    for step in TEST_STEPS:
        t0 = time.time()
        data = load_or_build_step(builder, step, cache_fp)
        verify_step_graph_causality(builder, data, step)

        tx = data["transaction"]
        target_idxs = torch.nonzero(tx.is_target_step, as_tuple=True)[0]
        hist_idxs = torch.nonzero(tx.is_history_tx, as_tuple=True)[0]
        mid = len(target_idxs) // 2
        group_a = target_idxs[:mid]
        group_b = target_idxs[mid:]
        assert len(group_a) > 0 and len(group_b) > 0

        # Temporal checks (Section 4)
        lags = step - tx.time_step
        assert torch.all(lags[tx.is_target_step] == 0), f"Non-zero target lag at step {step}"
        assert torch.all(lags[tx.is_history_tx] >= 1), f"Non-positive history lag at step {step}"

        model.eval()
        with torch.no_grad():
            base_logits, base_gate_w = model(
                data.x_dict,
                data.edge_index_dict,
                tx_time_step=tx.time_step,
                current_step=step,
                return_gate_weights=True,
            )
            # Layer-0 wallet output baseline
            tx_h0_base, _ = model.encode_transactions_pre_mp(
                tx.x, tx_time_step=tx.time_step, current_step=step
            )
            w_h0_base = model.wallet_proj(data["wallet"].x)
            l0_wallet_base = model.convs[0](
                {"transaction": tx_h0_base, "wallet": w_h0_base}, data.edge_index_dict
            )["wallet"]

            # 2a. Target feature perturbation on group_b
            x_tx_pert = tx.x.clone()
            x_tx_pert[group_b] = -123.456
            pert_logits, pert_gate_w = model(
                {"transaction": x_tx_pert, "wallet": data["wallet"].x},
                data.edge_index_dict,
                tx_time_step=tx.time_step,
                current_step=step,
                return_gate_weights=True,
            )
            tx_h0_pert, _ = model.encode_transactions_pre_mp(
                x_tx_pert, tx_time_step=tx.time_step, current_step=step
            )
            l0_wallet_pert = model.convs[0](
                {"transaction": tx_h0_pert, "wallet": w_h0_base}, data.edge_index_dict
            )["wallet"]

            max_logit_diff = float((base_logits[group_a] - pert_logits[group_a]).abs().max().item())
            max_gate_diff = float((base_gate_w[group_a] - pert_gate_w[group_a]).abs().max().item())
            max_l0_wallet_diff = float((l0_wallet_base - l0_wallet_pert).abs().max().item())

            assert max_logit_diff == 0.0, f"Step {step}: unperturbed target logits changed by {max_logit_diff}"
            assert max_gate_diff == 0.0, f"Step {step}: unperturbed target gate changed by {max_gate_diff}"
            assert max_l0_wallet_diff == 0.0, f"Step {step}: layer-0 wallet changed by {max_l0_wallet_diff}"

            # 2b. Target label mutation invariance (labels must never enter forward pass)
            tx.y.clone()  # confirm attribute presence; create mutated clone without touching data
            data_lbl_mut = data.clone()
            data_lbl_mut["transaction"].y = torch.full_like(tx.y, 999)
            data_lbl_mut["transaction"].binary_y = torch.where(
                tx.binary_y == 1, torch.zeros_like(tx.binary_y), torch.ones_like(tx.binary_y)
            )
            lbl_mut_logits = model(
                data_lbl_mut.x_dict,
                data_lbl_mut.edge_index_dict,
                tx_time_step=data_lbl_mut["transaction"].time_step,
                current_step=step,
            )
            max_lbl_diff = float((base_logits - lbl_mut_logits).abs().max().item())
            assert max_lbl_diff == 0.0, f"Step {step}: label mutation altered logits by {max_lbl_diff}"
            del data_lbl_mut, lbl_mut_logits, x_tx_pert, pert_logits, pert_gate_w, tx_h0_pert, l0_wallet_pert

        # 3. Gradient Isolation Tests (leaf tensor gradients only; zero weight updates)
        model.zero_grad()
        x_tx_leaf = tx.x.clone().detach().requires_grad_(True)
        x_w_leaf = data["wallet"].x.clone().detach().requires_grad_(True)
        grad_logits = model(
            {"transaction": x_tx_leaf, "wallet": x_w_leaf},
            data.edge_index_dict,
            tx_time_step=tx.time_step,
            current_step=step,
        )
        loss_a = grad_logits[group_a].sum()
        loss_a.backward()

        grad_peer_target = float(x_tx_leaf.grad[group_b].abs().max().item())
        grad_self_target = float(x_tx_leaf.grad[group_a].abs().max().item())
        grad_hist_tx = float(x_tx_leaf.grad[hist_idxs].abs().max().item())
        grad_wallet = float(x_w_leaf.grad.abs().max().item())

        assert grad_peer_target == 0.0, f"Step {step}: non-zero peer target grad {grad_peer_target}"
        assert grad_self_target > 0.0, f"Step {step}: zero self target grad"
        assert grad_wallet > 0.0, f"Step {step}: zero wallet input grad"
        assert grad_hist_tx > 0.0, f"Step {step}: zero historical tx grad via valid causal paths"

        # 3b. Direct Layer-0 wallet-update gradient wrt target transaction features
        model.zero_grad()
        x_tx_wcheck = tx.x.clone().detach().requires_grad_(True)
        tx_h0_wcheck, _ = model.encode_transactions_pre_mp(
            x_tx_wcheck, tx_time_step=tx.time_step, current_step=step
        )
        w_h0_wcheck = model.wallet_proj(data["wallet"].x)
        l0_w_out = model.convs[0](
            {"transaction": tx_h0_wcheck, "wallet": w_h0_wcheck}, data.edge_index_dict
        )["wallet"]
        l0_w_out.sum().backward()
        grad_target_to_wallet = float(x_tx_wcheck.grad[target_idxs].abs().max().item())
        grad_hist_to_wallet = float(x_tx_wcheck.grad[hist_idxs].abs().max().item())
        assert grad_target_to_wallet == 0.0, (
            f"Step {step}: target tx contributed gradient {grad_target_to_wallet} to wallet updates!"
        )
        assert grad_hist_to_wallet > 0.0, f"Step {step}: historical txs did not contribute to wallet updates!"

        rss, peak = get_memory_mb()
        rec = {
            "step": step,
            "n_tx": int(tx.num_nodes),
            "n_wallets": int(data["wallet"].num_nodes),
            "n_targets": int(len(target_idxs)),
            "n_history": int(len(hist_idxs)),
            "max_logit_diff": max_logit_diff,
            "max_gate_diff": max_gate_diff,
            "max_l0_wallet_diff": max_l0_wallet_diff,
            "max_lbl_diff": max_lbl_diff,
            "grad_peer_target": grad_peer_target,
            "grad_self_target": grad_self_target,
            "grad_hist_tx": grad_hist_tx,
            "grad_wallet": grad_wallet,
            "grad_target_to_wallet": grad_target_to_wallet,
            "time_s": round(time.time() - t0, 2),
            "rss_mb": round(rss, 1),
            "peak_mb": round(peak, 1),
        }
        records.append(rec)
        print(
            f"  Step {step:02d} PASSED ({rec['time_s']:.2f}s) | tx={rec['n_tx']:,} w={rec['n_wallets']:,} "
            f"| dLogit={max_logit_diff:.1e} dGate={max_gate_diff:.1e} dW0={max_l0_wallet_diff:.1e} dLbl={max_lbl_diff:.1e} "
            f"| gPeer={grad_peer_target:.1e} gTgt2W={grad_target_to_wallet:.1e} gHist={grad_hist_tx:.3e} gSelf={grad_self_target:.3e}"
        )

        del data, tx, grad_logits, loss_a, x_tx_leaf, x_w_leaf, x_tx_wcheck, l0_w_out, base_logits, base_gate_w
        gc.collect()

    return records


def verify_tx_flow_lin_l_reachability(builder: CausalGraphBuilder, cache_fp: str) -> None:
    """
    Section 3: Empirically verify why all 4 `tx_flow.lin_l` weights have exact 0.0 gradient
    under num_layers=2, and prove with an in-memory num_layers=3 check that layer-0
    `tx_flow.lin_l` becomes non-zero ONLY when an intermediate layer propagates
    `historical_tx -> wallet` before the final `wallet -> target_tx` layer.
    """
    print("\n[3b] Investigating `tx_flow.lin_l` zero-gradient reachability structure (Step 29)...")
    d29 = load_or_build_step(builder, 29, cache_fp)
    edge_types = list(d29.edge_types)
    tgt_mask = d29["transaction"].target_known_mask
    y_tgt = d29["transaction"].binary_y[tgt_mask].float()

    for n_layers in (2, 3):
        torch.manual_seed(42)
        m = CausalTempFreqHGNN(
            tx_in_channels=CAUSAL_TX_FEATURE_DIM,
            wallet_in_channels=CAUSAL_WALLET_DIM,
            edge_types=edge_types,
            hidden_channels=64,
            num_layers=n_layers,
            dropout=0.0,
            freq_mode="adaptive_fft",
            use_time_encoder=True,
            time_dim=8,
        )
        m.train()
        m.zero_grad()
        logits = m(
            d29.x_dict,
            d29.edge_index_dict,
            tx_time_step=d29["transaction"].time_step,
            current_step=29,
        )
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[tgt_mask], y_tgt)
        loss.backward()

        print(f"  num_layers={n_layers}:")
        for l_idx in range(n_layers):
            for rel in ("transaction__transaction_flow__transaction", "transaction__rev_transaction_flow__transaction"):
                p_l = m.convs[l_idx].rel_convs[rel].lin_l.weight
                p_r = m.convs[l_idx].rel_convs[rel].lin_r.weight
                g_l = float(p_l.grad.abs().max().item())
                g_r = float(p_r.grad.abs().max().item())
                print(f"    layer_{l_idx} {rel.split('__')[1]:20s} -> max|grad(lin_l)|={g_l:.3e}, max|grad(lin_r)|={g_r:.3e}")

        if n_layers == 2:
            for l_idx in (0, 1):
                for rel in ("transaction__transaction_flow__transaction", "transaction__rev_transaction_flow__transaction"):
                    assert float(m.convs[l_idx].rel_convs[rel].lin_l.weight.grad.abs().max().item()) == 0.0
        else:
            # With 3 layers, layer_0 tx_flow -> layer_1 (tx->wallet) -> layer_2 (wallet->target) gives non-zero grad!
            g_l0 = float(m.convs[0].rel_convs["transaction__transaction_flow__transaction"].lin_l.weight.grad.abs().max().item())
            g_l2 = float(m.convs[2].rel_convs["transaction__transaction_flow__transaction"].lin_l.weight.grad.abs().max().item())
            assert g_l0 > 0.0 and g_l2 == 0.0
        del m, logits, loss
    del d29
    gc.collect()


def verify_temporal_encoder_future_safeguards(builder: CausalGraphBuilder, cache_fp: str) -> None:
    """
    Section 4: Verify future-timestamp rejection and prove perturbing future transactions
    (`time_step > current_step`) in an in-memory builder clone leaves Step-29 graph
    and predictions bit-for-bit identical.
    """
    print("\n[4] Verifying Temporal Encoder Future Rejection & Future-Timestamp Perturbation Invariance...")
    d29 = load_or_build_step(builder, 29, cache_fp)
    torch.manual_seed(42)
    model = CausalTempFreqHGNN(
        tx_in_channels=CAUSAL_TX_FEATURE_DIM,
        wallet_in_channels=CAUSAL_WALLET_DIM,
        edge_types=list(d29.edge_types),
        hidden_channels=64,
        num_layers=2,
        dropout=0.0,
        freq_mode="adaptive_fft",
        use_time_encoder=True,
        time_dim=8,
    )
    model.eval()

    # 4a. Direct rejection of future timestamp inside Module B / model.forward
    bad_time = d29["transaction"].time_step.clone()
    bad_time[0] = 30  # future timestamp relative to current_step=29
    rejected = False
    try:
        with torch.no_grad():
            model(d29.x_dict, d29.edge_index_dict, tx_time_step=bad_time, current_step=29)
    except ValueError:
        rejected = True
    assert rejected, "Model failed to reject future tx_time_step > current_step!"
    print("  Future timestamp rejection (tx_time=30 at current_step=29 -> ValueError): PASSED")

    # 4b. Simulate changing future transactions (time > 29 -> shifted/corrupted features, times, labels)
    # on a temporary in-memory CausalGraphBuilder view without modifying disk data
    with torch.no_grad():
        logits_orig = model(
            d29.x_dict,
            d29.edge_index_dict,
            tx_time_step=d29["transaction"].time_step,
            current_step=29,
        )

    orig_tx_time = np.asarray(builder.tx_time).copy()
    orig_tx_norm = np.asarray(builder.tx_norm).copy()
    orig_tx_labels = np.asarray(builder.tx_labels).copy()
    future_mask = orig_tx_time > 29

    # Create shallow proxy holding mutated future arrays (> 29) in memory only
    class _PerturbedFutureView:
        pass

    proxy = _PerturbedFutureView()
    proxy.__dict__.update(builder.__dict__)
    mod_time = orig_tx_time.copy()
    mod_time[future_mask] = 49
    mod_norm = orig_tx_norm.copy()
    mod_norm[future_mask] = -99.0
    mod_labels = orig_tx_labels.copy()
    mod_labels[future_mask] = 1
    proxy.tx_time = mod_time
    proxy.tx_norm = mod_norm
    proxy.tx_labels = mod_labels

    # Also shift future edge timestamps (> 29 -> 49) in memory
    proxy.tx_edge_time = np.where(np.asarray(builder.tx_edge_time) > 29, 49, np.asarray(builder.tx_edge_time))
    proxy.wt_edge_time = np.where(np.asarray(builder.wt_edge_time) > 29, 49, np.asarray(builder.wt_edge_time))
    proxy.tw_edge_time = np.where(np.asarray(builder.tw_edge_time) > 29, 49, np.asarray(builder.tw_edge_time))

    d29_fut = CausalGraphBuilder.build_step_graph(proxy, step=29, compact_wallets=True, verify=True)
    with torch.no_grad():
        logits_fut = model(
            d29_fut.x_dict,
            d29_fut.edge_index_dict,
            tx_time_step=d29_fut["transaction"].time_step,
            current_step=29,
        )
    fut_diff = float((logits_orig - logits_fut).abs().max().item())
    assert fut_diff == 0.0, f"Future perturbation changed Step-29 predictions by {fut_diff}!"
    print(f"  Future-data & future-timestamp perturbation invariance (Step 29): max |diff| = {fut_diff:.1e} PASSED")

    del d29, d29_fut, model, logits_orig, logits_fut, mod_time, mod_norm, mod_labels
    gc.collect()


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="There exist node types.*representations do not get updated.*",
    )
    print("=" * 84)
    print("STAGE 2: STRICT CAUSAL & GRADIENT ISOLATION VERIFICATION (CausalTempFreqHGNN)")
    print("=" * 84)

    builder = CausalGraphBuilder()
    cache_fp = compute_cache_fingerprint(compact_wallets=True)

    print("\n[1-3a] Multi-step Graph Causality, Target Perturbation, Label Invariance & Gradient Isolation...")
    run_step_isolation_suite(builder, cache_fp)
    verify_tx_flow_lin_l_reachability(builder, cache_fp)
    verify_temporal_encoder_future_safeguards(builder, cache_fp)

    assert compute_cache_fingerprint(compact_wallets=True) == cache_fp
    rss, peak = get_memory_mb()
    print("\n" + "=" * 84)
    print(f"STAGE 2 ASSESSMENT: ALL CHECKS PASSED! | Final RSS={rss:.1f} MB | Peak={peak:.1f} MB")
    print("=" * 84)


if __name__ == "__main__":
    main()
