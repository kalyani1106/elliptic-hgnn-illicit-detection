"""
Verification suite for Stage 5 & Stage 6 strictly causal per-step HeteroData
graphs constructed by src/causal_hgnn_data.py.

Verifies:
1. Temporal isolation (only t <= step nodes; zero t > step; strict t < step context).
2. Target isolation & 2-hop non-reachability:
   - Out-degree == 0 for every target node across all 6 edge types.
   - Zero 1-hop and 2-hop directed paths from any target node to wallets or peers.
   - Empirical AdaptiveRelationHGNN forward & gradient checks proving:
     (a) target transactions cannot update wallet representations in layer 0,
     (b) perturbing half the target nodes does not change any other target logit,
     (c) backpropagating target logits yields exact 0.0 gradients on peer target nodes.
   - Clean execution at step 1 when historical edges are empty (2, 0).
3. Edge-direction & wallet compaction equivalence (compact vs uncompacted).
4. Feature alignment (93 local_only tx features, 27 causal wallet features).
5. Strict-past wallet lookup, split disjointness, label separation, & reproducibility.
6. Per-step node/edge count, tensor shape, and peak memory reporting.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_causal_wallet_features import (
    CAUSAL_WALLET_DIM,
    TEMPORAL_DIR,
    assemble_raw_causal_wallet_features,
    normalize_causal_wallet_features,
)
from causal_hgnn_data import (
    CAUSAL_TX_FEATURE_DIM,
    CausalGraphBuilder,
    DEFAULT_STEP_CACHE_DIR,
    _CACHE_SOURCE_FILES,
    compute_cache_fingerprint,
)
from hgnn_model import build_hgnn_model

REPORT_STEPS = [1, 2, 29, 30, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]
COMPACT_CHECK_STEPS = [1, 2, 29, 30, 40, 49]


def get_mem_mb() -> tuple[float, float]:
    info = psutil.Process(os.getpid()).memory_info()
    return info.rss / (1024 ** 2), getattr(info, "peak_wset", info.rss) / (1024 ** 2)


def verify_two_hop_target_isolation(data) -> None:
    """Explicitly check 1-hop and 2-hop directed reachability from target nodes."""
    tx = data["transaction"]
    target_mask = tx.is_target_step
    target_nodes = set(torch.nonzero(target_mask, as_tuple=True)[0].tolist())
    assert len(target_nodes) > 0

    # 1. Every edge with src_type == 'transaction' must NOT originate from target_nodes
    reached_wallets = set()
    reached_txs = set()
    for et in data.edge_types:
        src_type, _, dst_type = et
        ei = data[et].edge_index
        if ei.shape[1] == 0 or src_type != "transaction":
            continue
        src_list = ei[0].tolist()
        dst_list = ei[1].tolist()
        for u, v in zip(src_list, dst_list):
            if u in target_nodes:
                if dst_type == "wallet":
                    reached_wallets.add(v)
                else:
                    reached_txs.add(v)

    assert len(reached_wallets) == 0, f"Target txs updated {len(reached_wallets)} wallets!"
    assert len(reached_txs) == 0, f"Target txs reached {len(reached_txs)} transactions!"

    # 2. Explicitly trace 2-hop tx -> wallet -> target_tx paths:
    # Even if we check which transactions CAN reach target_txs in 2 hops via wallets:
    # sources of (tx -> wallet) MUST all be strictly historical (time_step < step).
    two_hop_sources_via_wallet = set()
    for tx_to_w_et in [("transaction", "outputs_to", "wallet"), ("transaction", "rev_inputs_to", "wallet")]:
        ei = data[tx_to_w_et].edge_index
        if ei.shape[1] > 0:
            two_hop_sources_via_wallet.update(ei[0].tolist())

    assert len(two_hop_sources_via_wallet & target_nodes) == 0, (
        "Target-to-target 2-hop path through wallet detected!"
    )


def verify_model_forward_and_gradient_isolation(builder: CausalGraphBuilder) -> None:
    """
    Empirically verify with AdaptiveRelationHGNN (93 tx, 27 wallet, h=64, l=2):
      - Step 1 (empty historical edges) & Step 40 run cleanly with finite outputs/grads.
      - Layer-0 wallet representations are invariant to target transaction features.
      - Target transaction logits are bit-for-bit invariant to perturbing peer targets.
      - Gradients from target group A onto target group B features are identically 0.0.
    """
    print("\n[3/5] Running AdaptiveRelationHGNN empirical isolation & gradient tests...")

    # First check step 1 (empty historical edge tensors)
    d1 = builder.build_step_graph(1, compact_wallets=True, verify=True)
    torch.manual_seed(42)
    model = build_hgnn_model(
        tx_in_channels=CAUSAL_TX_FEATURE_DIM,
        wallet_in_channels=CAUSAL_WALLET_DIM,
        edge_types=list(d1.edge_types),
        model_type="adaptive_hgnn",
        hidden_channels=64,
        num_layers=2,
        dropout=0.0,  # deterministic evaluation check
    )
    model.eval()
    logits1 = model(d1.x_dict, d1.edge_index_dict)
    assert logits1.shape == (d1["transaction"].num_nodes,)
    assert torch.isfinite(logits1).all()
    print(f"  Step 01 forward check (empty historical edges): logits={tuple(logits1.shape)}, finite=True")
    del d1, logits1

    # Now test step 40 thoroughly
    d40 = builder.build_step_graph(40, compact_wallets=True, verify=True)
    target_idxs = torch.nonzero(d40["transaction"].is_target_step, as_tuple=True)[0]
    mid = len(target_idxs) // 2
    group_a = target_idxs[:mid]
    group_b = target_idxs[mid:]
    assert len(group_a) > 0 and len(group_b) > 0

    with torch.no_grad():
        base_tx_h0, base_h_dict = model.encode(d40.x_dict, d40.edge_index_dict)
        base_logits = model(d40.x_dict, d40.edge_index_dict)
        # Also verify layer-0 wallet output directly
        h0_init = {nt: model.input_proj[nt](x) for nt, x in d40.x_dict.items()}
        l0_out_base = model.convs[0](h0_init, d40.edge_index_dict)["wallet"].detach().clone()

    # Perturb ALL target transactions in group_b
    x_tx_pert = d40["transaction"].x.clone()
    x_tx_pert[group_b] = -999.0
    x_dict_pert = {"transaction": x_tx_pert, "wallet": d40["wallet"].x}

    with torch.no_grad():
        pert_logits = model(x_dict_pert, d40.edge_index_dict)
        h0_pert = {nt: model.input_proj[nt](x) for nt, x in x_dict_pert.items()}
        l0_out_pert = model.convs[0](h0_pert, d40.edge_index_dict)["wallet"]

    # Check (a): layer-0 wallet representation completely unchanged despite target corruption
    assert torch.equal(l0_out_base, l0_out_pert), (
        "Layer-0 wallet representations changed when target transactions were perturbed!"
    )
    # Check (b): group_a logits completely unchanged despite group_b corruption
    assert torch.equal(base_logits[group_a], pert_logits[group_a]), (
        "Perturbing contemporaneous target peer group_b altered group_a logits!"
    )

    # Check (c): exact zero gradient wrt peer target features
    x_tx_leaf = d40["transaction"].x.clone().detach().requires_grad_(True)
    x_w_leaf = d40["wallet"].x.clone().detach().requires_grad_(True)
    logits_grad = model({"transaction": x_tx_leaf, "wallet": x_w_leaf}, d40.edge_index_dict)
    loss_a = logits_grad[group_a].sum()
    loss_a.backward()

    max_peer_grad = float(x_tx_leaf.grad[group_b].abs().max())
    min_self_grad = float(x_tx_leaf.grad[group_a].abs().max())
    assert max_peer_grad == 0.0, f"Non-zero gradient ({max_peer_grad}) leaked from group_a to group_b!"
    assert min_self_grad > 0.0, "Group_a self-gradient is unexpectedly zero."

    print(
        f"  PASSED Step 40 isolation: layer-0 wallet invariance=True | "
        f"peer forward invariance=True | max |grad(group_b)|={max_peer_grad:.1e}"
    )


def verify_compaction_and_alignment(builder: CausalGraphBuilder) -> None:
    print("\n[4/5] Checking compaction equivalence, feature alignment, split integrity & reproducibility...")
    tx_local_norm = builder.tx_norm

    for step in COMPACT_CHECK_STEPS:
        dc = builder.build_step_graph(step, compact_wallets=True, verify=True)
        du = builder.build_step_graph(step, compact_wallets=False, verify=True)

        # Feature alignment checks
        g_tx = dc["transaction"].global_index.numpy()
        exp_tx_x = torch.from_numpy(np.asarray(tx_local_norm[g_tx], dtype=np.float32))
        assert torch.equal(dc["transaction"].x, exp_tx_x), f"Tx feature mismatch at step {step}."

        g_w = dc["wallet"].global_index.numpy()
        exp_w_raw = assemble_raw_causal_wallet_features(step, builder.causal_tables, wallet_indices=g_w)
        exp_w_norm = torch.from_numpy(normalize_causal_wallet_features(exp_w_raw, builder.wallet_scaler))
        assert torch.equal(dc["wallet"].x, exp_w_norm), f"Wallet feature mismatch at step {step}."
        assert torch.equal(dc["wallet"].x, du["wallet"].x[g_w]), f"Compact vs uncompacted wallet.x mismatch at step {step}."

        # Edge compaction identity
        for et in dc.edge_types:
            src_t, _, dst_t = et
            ec = dc[et].edge_index
            eu = du[et].edge_index
            assert ec.shape == eu.shape, f"Edge count mismatch for {et} at step {step}."
            if ec.shape[1] > 0:
                ec_g0 = g_w[ec[0].numpy()] if src_t == "wallet" else ec[0].numpy()
                ec_g1 = g_w[ec[1].numpy()] if dst_t == "wallet" else ec[1].numpy()
                eu_0 = eu[0].numpy()
                eu_1 = eu[1].numpy()
                assert np.array_equal(ec_g0, eu_0) and np.array_equal(ec_g1, eu_1), (
                    f"Compacted edge endpoint mismatch for {et} at step {step}."
                )

    # Reproducibility check on step 40
    d40_a = builder.build_step_graph(40, compact_wallets=True, verify=True)
    d40_b = builder.build_step_graph(40, compact_wallets=True, verify=True)
    assert torch.equal(d40_a["transaction"].x, d40_b["transaction"].x)
    assert torch.equal(d40_a["wallet"].x, d40_b["wallet"].x)
    assert torch.equal(d40_a["transaction"].target_known_mask, d40_b["transaction"].target_known_mask)
    for et in d40_a.edge_types:
        assert torch.equal(d40_a[et].edge_index, d40_b[et].edge_index)

    # Label separation & split totals across val (30-39) and test (40-49)
    val_total = 0
    for s in range(30, 40):
        dv = builder.build_step_graph(s, compact_wallets=True, verify=True)
        val_total += int(dv["transaction"].target_known_mask.sum())
    test_total = 0
    for s in range(40, 50):
        dt = builder.build_step_graph(s, compact_wallets=True, verify=True)
        test_total += int(dt["transaction"].target_known_mask.sum())
    assert val_total == 8999, f"Expected 8999 val known targets across steps 30-39, got {val_total}"
    assert test_total == 11184, f"Expected 11184 test known targets across steps 40-49, got {test_total}"

    print(
        f"  PASSED: compaction equivalence, 93-dim tx & 27-dim wallet alignment, "
        f"reproducibility, and split totals (val={val_total}, test={test_total})."
    )


def verify_cache_parity_and_invalidation(builder: CausalGraphBuilder) -> None:
    """
    Build disk cache for steps 1..39, compare EVERY cached step tensor-for-tensor
    against fresh on-the-fly construction, report disk size, and verify automatic
    invalidation when source artifacts, configs, or cached headers change.
    """
    print("=" * 80)
    print("CACHE PARITY & INVALIDATION VERIFICATION (STEPS 1-39)")
    print("=" * 80)

    t0 = time.time()
    fp = builder.build_and_cache_steps(
        steps=range(1, 40),
        cache_dir=DEFAULT_STEP_CACHE_DIR,
        compact_wallets=True,
        force_rebuild=False,
    )
    print(f"Cache built/verified for steps 1-39 in {time.time() - t0:.2f} s | fingerprint={fp[:16]}...")

    # Check total disk size of cache
    total_bytes = sum(p.stat().st_size for p in DEFAULT_STEP_CACHE_DIR.glob("*") if p.is_file())
    print(f"Cache disk footprint ({DEFAULT_STEP_CACHE_DIR}): {total_bytes / (1024 ** 3):.2f} GB ({total_bytes / (1024 ** 2):.1f} MB)")

    # Exact parity check across ALL steps 1..39
    print("Comparing cached vs fresh on-the-fly graphs for ALL 39 steps (1..39)...")
    tx_attr_keys = [
        "x", "y", "binary_y", "time_step", "known_mask",
        "is_history_tx", "is_target_step", "target_known_mask",
        "train_mask", "val_mask", "test_mask", "global_index",
    ]
    w_attr_keys = ["x", "observed_before_step", "global_index"]

    for step in range(1, 40):
        d_cached = builder.load_cached_step_graph(
            step=step,
            cache_dir=DEFAULT_STEP_CACHE_DIR,
            expected_fingerprint=fp,
            compact_wallets=True,
            verify=True,
        )
        d_fresh = builder.build_step_graph(step=step, compact_wallets=True, verify=True)

        assert list(d_cached.edge_types) == list(d_fresh.edge_types), f"Edge types mismatch at step {step}"
        assert len(d_cached.edge_types) == 6, f"Expected 6 edge types at step {step}"

        for k in tx_attr_keys:
            assert torch.equal(getattr(d_cached["transaction"], k), getattr(d_fresh["transaction"], k)), (
                f"transaction.{k} mismatch at step {step}!"
            )
        # Verify original transaction IDs match
        assert np.array_equal(
            builder.tx_ids[d_cached["transaction"].global_index.numpy()],
            builder.tx_ids[d_fresh["transaction"].global_index.numpy()],
        ), f"tx_ids mismatch at step {step}!"

        for k in w_attr_keys:
            assert torch.equal(getattr(d_cached["wallet"], k), getattr(d_fresh["wallet"], k)), (
                f"wallet.{k} mismatch at step {step}!"
            )

        for et in d_fresh.edge_types:
            assert torch.equal(d_cached[et].edge_index, d_fresh[et].edge_index), (
                f"edge_index mismatch for {et} at step {step}!"
            )

        del d_cached, d_fresh

    print("  PASSED: 39/39 steps matched bit-for-bit across all tx/wallet features, 6 edge tensors, IDs, and masks.")

    # Cache invalidation tests inside isolated temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        # 1. Config change changes fingerprint
        fp_uncompact = compute_cache_fingerprint(compact_wallets=False)
        assert fp_uncompact != fp, "Config change (compact_wallets=False) did not change fingerprint!"

        # 2. Source file 1-byte change changes fingerprint
        src_copy_dir = tmp_path / "src_copy"
        src_copy_dir.mkdir(parents=True, exist_ok=True)
        meta_copy = src_copy_dir / "causal_wallet_metadata.json"
        meta_copy.write_bytes(_CACHE_SOURCE_FILES[-1].read_bytes() + b" ")
        modified_sources = _CACHE_SOURCE_FILES[:-1] + (meta_copy,)
        fp_mod_src = compute_cache_fingerprint(compact_wallets=True, source_files=modified_sources)
        assert fp_mod_src != fp, "Source artifact modification did not change fingerprint!"

        # 3. Stale cached .pt with mismatched fingerprint is rejected and rebuilt cleanly
        stale_pt = tmp_path / "causal_step_02.pt"
        d_orig = builder.build_step_graph(step=2, compact_wallets=True, verify=True)
        d_corrupt = d_orig.clone()
        d_corrupt["transaction"].x.zero_()  # Sentinel value that MUST NOT be returned!
        torch.save({"fingerprint": "stale_old_fp", "step": 2, "data": d_corrupt}, stale_pt)

        d_reloaded = builder.load_cached_step_graph(
            step=2,
            cache_dir=tmp_path,
            expected_fingerprint=fp,
            compact_wallets=True,
            verify=True,
        )
        assert torch.equal(d_reloaded["transaction"].x, d_orig["transaction"].x), (
            "Stale cache entry was silently reused instead of rebuilt!"
        )
        rebuilt_blob = torch.load(stale_pt, map_location="cpu", weights_only=False)
        assert rebuilt_blob["fingerprint"] == fp, "Rebuilt cache entry did not update fingerprint!"

    print("  PASSED: Cache invalidation verified for config change, source artifact hash change, and stale .pt rejection.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify causal per-step graphs and optional disk cache.")
    parser.add_argument("--verify-cache", action="store_true", help="Build and verify disk cache parity (steps 1-39) and invalidation.")
    args = parser.parse_args()

    t0 = time.time()
    builder = CausalGraphBuilder()

    if args.verify_cache:
        verify_cache_parity_and_invalidation(builder)
        rss, peak = get_mem_mb()
        print(f"Memory & Timing Summary: RSS={rss:.1f} MB | Peak={peak:.1f} MB | Elapsed={time.time() - t0:.2f} s")
        return

    print("=" * 80)
    print("VERIFYING STRICTLY CAUSAL PER-STEP GRAPHS (STAGE 6)")
    print("=" * 80)

    builder = CausalGraphBuilder()

    print("\n[1/5 & 2/5] Building & verifying temporal + 2-hop isolation across boundary and test steps:")
    header = (
        f"{'Step':>4} | {'TxNodes':>7} | {'WalletNodes':>11} | {'W_Hist':>7} | "
        f"{'TgtKnown':>8} | {'Ill':>4} | {'Lic':>4} | "
        f"{'tx_flow':>7} | {'inputs':>7} | {'outputs':>7} | {'rev_in':>7} | {'rev_out':>7}"
    )
    print(header)
    print("-" * len(header))

    for step in REPORT_STEPS:
        d = builder.build_step_graph(step, compact_wallets=True, verify=True)
        verify_two_hop_target_isolation(d)

        tx = d["transaction"]
        w = d["wallet"]
        tgt_known = tx.target_known_mask
        y_tgt = tx.binary_y[tgt_known]
        n_ill = int((y_tgt == 1).sum())
        n_lic = int((y_tgt == 0).sum())

        print(
            f"{step:4d} | {tx.num_nodes:7d} | {w.num_nodes:11d} | {int(w.observed_before_step.sum()):7d} | "
            f"{int(tgt_known.sum()):8d} | {n_ill:4d} | {n_lic:4d} | "
            f"{d[('transaction', 'transaction_flow', 'transaction')].edge_index.shape[1]:7d} | "
            f"{d[('wallet', 'inputs_to', 'transaction')].edge_index.shape[1]:7d} | "
            f"{d[('transaction', 'outputs_to', 'wallet')].edge_index.shape[1]:7d} | "
            f"{d[('transaction', 'rev_inputs_to', 'wallet')].edge_index.shape[1]:7d} | "
            f"{d[('wallet', 'rev_outputs_to', 'transaction')].edge_index.shape[1]:7d}"
        )

    verify_model_forward_and_gradient_isolation(builder)
    verify_compaction_and_alignment(builder)

    rss, peak = get_mem_mb()
    print(f"\n[5/5] Memory & Timing Summary: RSS={rss:.1f} MB | Peak Working Set={peak:.1f} MB | Elapsed={time.time() - t0:.2f} s")
    print("=" * 80)
    print("ALL CAUSAL GRAPH VERIFICATION CHECKS PASSED!")
    print("=" * 80)


if __name__ == "__main__":
    main()
