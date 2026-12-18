"""
Stage 1 Unit Tests & Single-Step Memory/Gradient Verification for CausalTempFreqHGNN.

Runs strictly read-only checks (no training loops, no full epochs, no writes to
models/, results/, or caches/):
  1. Pure-PyTorch CPU FFT & inverse FFT round-trip and gradient tests.
  2. Module A (AdaptiveFeatureTransform with/without FFT) & FixedHaarWaveletTransform
     Parseval energy & shape checks.
  3. Module B (CausalRelativeTemporalEncoder) log1p(lag) + 8-dim Time2Vec +
     causal violation guard (lag < 0 raises ValueError).
  4. Module C (ModalityNormalizedGatedFusion) 3-way softmax weight sum & shape checks.
  5. Parameter count comparison against untouched baseline AdaptiveRelationHGNN.
  6. Cached Step 29 forward + backward (finite gradients on all parameters +
     eval target-perturbation invariance check) and in-memory Step 49 forward
     inference & memory footprint measurement.
"""

from __future__ import annotations

import gc
import os
import sys
import time
import warnings
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from causal_hgnn_data import (
    CAUSAL_TX_FEATURE_DIM,
    CAUSAL_WALLET_DIM,
    CausalGraphBuilder,
    DEFAULT_STEP_CACHE_DIR,
    compute_cache_fingerprint,
)
from causal_temp_freq_model import (
    AdaptiveFeatureTransform,
    CausalRelativeTemporalEncoder,
    CausalTempFreqHGNN,
    FixedHaarWaveletTransform,
    ModalityNormalizedGatedFusion,
)
from hgnn_model import AdaptiveRelationHGNN


def get_memory_mb() -> tuple[float, float]:
    info = psutil.Process(os.getpid()).memory_info()
    rss = info.rss / (1024 ** 2)
    peak = getattr(info, "peak_wset", info.rss) / (1024 ** 2)
    return float(rss), float(peak)


def binary_focal_loss_mean(
    logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.75, gamma: float = 2.0
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    loss = ((1.0 - pt) ** gamma) * bce
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (alpha_t * loss).mean()


def test_cpu_fft_and_modules() -> None:
    print("\n[1/5] Testing CPU FFT/iFFT and individual Modules A, Fixed Haar, B, C...")
    torch.manual_seed(42)

    # 1a. CPU rfft / irfft round-trip accuracy
    z = torch.randn(128, 64, dtype=torch.float32)
    z_spec = torch.fft.rfft(z, dim=-1)
    assert z_spec.shape == (128, 33), f"Unexpected rfft shape: {z_spec.shape}"
    z_rec = torch.fft.irfft(z_spec, n=64, dim=-1)
    max_err = float((z - z_rec).abs().max().item())
    assert max_err < 1e-5, f"rfft/irfft round-trip error too large: {max_err}"
    print(f"  CPU rfft/irfft round-trip max error (N=128, H=64): {max_err:.2e}")

    # 1b. Module A (with FFT and without FFT)
    x_tx = torch.randn(32, CAUSAL_TX_FEATURE_DIM, requires_grad=True)
    mod_a_fft = AdaptiveFeatureTransform(CAUSAL_TX_FEATURE_DIM, 64, dropout=0.0, use_fft=True)
    out_fft = mod_a_fft(x_tx)
    assert out_fft.shape == (32, 64)
    assert torch.isfinite(out_fft).all()
    out_fft.sum().backward()
    assert x_tx.grad is not None and torch.isfinite(x_tx.grad).all()
    assert mod_a_fft.spectral_weight.grad is not None and torch.isfinite(mod_a_fft.spectral_weight.grad).all()
    assert float(mod_a_fft.spectral_weight.grad.abs().sum().item()) > 0.0

    mod_a_mlp = AdaptiveFeatureTransform(CAUSAL_TX_FEATURE_DIM, 64, dropout=0.0, use_fft=False)
    out_mlp = mod_a_mlp(x_tx.detach())
    assert out_mlp.shape == (32, 64) and torch.isfinite(out_mlp).all()
    print("  Module A (adaptive_fft & adaptive_mlp): shapes & finite FFT grads PASSED")

    # 1c. Fixed Haar Level-2 baseline + orthonormal Parseval energy preservation on even D=64
    haar_even = FixedHaarWaveletTransform(64, 64, dropout=0.0)
    x_even = torch.randn(16, 64)
    coeffs_even = haar_even.decompose(x_even)
    assert coeffs_even.shape == (16, 64)
    energy_diff = float((x_even.pow(2).sum(dim=-1) - coeffs_even.pow(2).sum(dim=-1)).abs().max().item())
    assert energy_diff < 1e-4, f"Haar orthonormal energy mismatch: {energy_diff}"

    haar_93 = FixedHaarWaveletTransform(CAUSAL_TX_FEATURE_DIM, 64, dropout=0.0)
    assert haar_93.haar_coeff_dim == 95, f"Expected 95 Haar dims for 93 input, got {haar_93.haar_coeff_dim}"
    out_haar = haar_93(x_tx.detach())
    assert out_haar.shape == (32, 64) and torch.isfinite(out_haar).all()
    print(f"  Fixed Haar Level-2 baseline: D=93 -> coeffs=95 -> H=64, Parseval diff={energy_diff:.2e} PASSED")

    # 1d. Module B (CausalRelativeTemporalEncoder) + strict non-negative lag enforcement
    mod_b = CausalRelativeTemporalEncoder(hidden_channels=64, time_dim=8, dropout=0.0)
    t_steps = torch.cat([torch.arange(1, 30), torch.tensor([29, 29, 29])])
    t2v = mod_b.encode_time2vec(t_steps, current_step=29)
    assert t2v.shape == (len(t_steps), 8) and torch.isfinite(t2v).all()
    out_b = mod_b(t_steps, current_step=29)
    assert out_b.shape == (len(t_steps), 64) and torch.isfinite(out_b).all()

    caught_future = False
    try:
        mod_b(torch.tensor([30], dtype=torch.long), current_step=29)
    except ValueError:
        caught_future = True
    assert caught_future, "Module B failed to reject negative lag (future tx_time_step > current_step)!"
    print("  Module B (Time2Vec dim=8, log1p(lag)) & negative-lag guard: PASSED")

    # 1e. Module C (ModalityNormalizedGatedFusion)
    mod_c = ModalityNormalizedGatedFusion(["raw", "freq", "time"], hidden_channels=64)
    fused, weights = mod_c({"raw": out_fft.detach(), "freq": out_haar.detach(), "time": out_b.detach()})
    assert fused.shape == (32, 64) and weights.shape == (32, 3)
    assert torch.isfinite(fused).all() and torch.isfinite(weights).all()
    sum_err = float((weights.sum(dim=-1) - 1.0).abs().max().item())
    assert sum_err < 1e-6, f"Softmax gate weights do not sum to 1: {sum_err}"
    print(f"  Module C (3-way normalized softmax gate): max weight-sum error={sum_err:.2e} PASSED")


def test_parameter_counts(edge_types: list) -> None:
    print("\n[2/5] Comparing parameter counts against untouched AdaptiveRelationHGNN (h=64, l=2)...")
    baseline = AdaptiveRelationHGNN(
        tx_in_channels=CAUSAL_TX_FEATURE_DIM,
        wallet_in_channels=CAUSAL_WALLET_DIM,
        edge_types=edge_types,
        hidden_channels=64,
        num_layers=2,
        dropout=0.3,
    )
    base_params = sum(p.numel() for p in baseline.parameters())

    variants = [
        ("CausalTempFreqHGNN (adaptive_fft + Time2Vec + 3-way Gate)", "adaptive_fft", True),
        ("CausalTempFreqHGNN (adaptive_mlp + Time2Vec + 3-way Gate)", "adaptive_mlp", True),
        ("CausalTempFreqHGNN (fixed_haar + Time2Vec + 3-way Gate)", "fixed_haar", True),
        ("CausalTempFreqHGNN (raw + Time2Vec + 2-way Gate)", "none", True),
    ]
    print(f"  Baseline AdaptiveRelationHGNN (untouched): {base_params:,} params")
    for label, fmode, use_t in variants:
        m = CausalTempFreqHGNN(
            tx_in_channels=CAUSAL_TX_FEATURE_DIM,
            wallet_in_channels=CAUSAL_WALLET_DIM,
            edge_types=edge_types,
            hidden_channels=64,
            num_layers=2,
            dropout=0.3,
            freq_mode=fmode,
            use_time_encoder=use_t,
            time_dim=8,
        )
        total_p = sum(p.numel() for p in m.parameters())
        delta = total_p - base_params
        pct = 100.0 * delta / base_params
        print(f"  {label}: {total_p:,} params (+{delta:,}, +{pct:.2f}%)")
        if fmode == "adaptive_fft" and use_t:
            sub_counts = {
                name: sum(p.numel() for p in sub.parameters())
                for name, sub in m.named_children()
            }
            print(f"    Submodule breakdown: {sub_counts}")


def test_step_29_forward_backward_and_isolation(builder: CausalGraphBuilder, cache_fp: str) -> None:
    print("\n[3/5] Running Cached Step-29 Forward + Backward + Isolation Checks...")
    t0 = time.time()
    d29 = builder.load_cached_step_graph(
        step=29,
        cache_dir=DEFAULT_STEP_CACHE_DIR,
        expected_fingerprint=cache_fp,
        compact_wallets=True,
        verify=True,
    )
    load_t = time.time() - t0
    rss, peak = get_memory_mb()
    print(
        f"  Loaded Step 29 in {load_t:.2f}s | tx={tuple(d29['transaction'].x.shape)} "
        f"| wallet={tuple(d29['wallet'].x.shape)} | RSS={rss:.1f} MB | Peak={peak:.1f} MB"
    )

    torch.manual_seed(42)
    model = CausalTempFreqHGNN(
        tx_in_channels=CAUSAL_TX_FEATURE_DIM,
        wallet_in_channels=CAUSAL_WALLET_DIM,
        edge_types=list(d29.edge_types),
        hidden_channels=64,
        num_layers=2,
        dropout=0.3,
        freq_mode="adaptive_fft",
        use_time_encoder=True,
        time_dim=8,
    )

    # Forward + Backward check on Step 29 target_known_mask
    model.train()
    model.zero_grad()
    t1 = time.time()
    logits, tx_repr, gate_w = model(
        d29.x_dict,
        d29.edge_index_dict,
        tx_time_step=d29["transaction"].time_step,
        current_step=d29.time_step,
        return_embeddings=True,
        return_gate_weights=True,
    )
    n_tx = d29["transaction"].num_nodes
    assert logits.shape == (n_tx,), f"Expected ({n_tx},), got {logits.shape}"
    assert tx_repr.shape == (n_tx, 128), f"Expected ({n_tx}, 128), got {tx_repr.shape}"
    assert gate_w.shape == (n_tx, 3), f"Expected ({n_tx}, 3), got {gate_w.shape}"
    assert torch.isfinite(logits).all(), "Non-finite logits on Step 29!"
    assert torch.isfinite(tx_repr).all(), "Non-finite tx_repr on Step 29!"
    assert torch.isfinite(gate_w).all(), "Non-finite gate weights on Step 29!"

    tgt_mask = d29["transaction"].target_known_mask
    y_tgt = d29["transaction"].binary_y[tgt_mask].float()
    loss = binary_focal_loss_mean(logits[tgt_mask], y_tgt)
    assert torch.isfinite(loss), "Non-finite focal loss on Step 29!"
    loss.backward()
    fb_time = time.time() - t1

    bad_grads = []
    zero_grads = []
    for name, p in model.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all():
            bad_grads.append(name)
        elif float(p.grad.abs().max().item()) == 0.0:
            zero_grads.append(name)

    assert not bad_grads, f"Missing or non-finite gradients: {bad_grads}"
    expected_zero_txflow = {
        "convs.0.rel_convs.transaction__transaction_flow__transaction.lin_l.weight",
        "convs.0.rel_convs.transaction__rev_transaction_flow__transaction.lin_l.weight",
        "convs.1.rel_convs.transaction__transaction_flow__transaction.lin_l.weight",
        "convs.1.rel_convs.transaction__rev_transaction_flow__transaction.lin_l.weight",
    }
    unexpected_zero = [n for n in zero_grads if n not in expected_zero_txflow]
    assert not unexpected_zero, f"Unexpected exact zero-gradient parameters: {unexpected_zero}"

    rss, peak = get_memory_mb()
    print(
        f"  Step 29 Forward+Backward time: {fb_time:.2f}s | Loss={loss.item():.4f} | "
        f"Targets={int(tgt_mask.sum())} | RSS={rss:.1f} MB | Peak={peak:.1f} MB"
    )
    print(
        f"  All {sum(1 for _ in model.parameters())} parameter tensors have finite gradients "
        f"(all Stage-1 encoder/fusion/wallet-edge/classifier params non-zero; "
        f"{len(zero_grads)} expected zero-grad 2-layer tx_flow lin_l params): PASSED"
    )
    print(f"  Mean 3-way gate weights (all tx): {model.get_modality_weights()}")

    # Quick target-perturbation causal isolation check on Step 29 (eval mode)
    model.eval()
    with torch.no_grad():
        logits_orig = model(
            d29.x_dict,
            d29.edge_index_dict,
            tx_time_step=d29["transaction"].time_step,
            current_step=d29.time_step,
        )
        tx_x_pert = d29["transaction"].x.clone()
        target_indices = torch.nonzero(d29["transaction"].is_target_step, as_tuple=True)[0]
        half = len(target_indices) // 2
        pert_group = target_indices[:half]
        unpert_group = target_indices[half:]
        tx_x_pert[pert_group] = tx_x_pert[pert_group] + 5.0

        pert_x_dict = {"transaction": tx_x_pert, "wallet": d29["wallet"].x}
        logits_pert = model(
            pert_x_dict,
            d29.edge_index_dict,
            tx_time_step=d29["transaction"].time_step,
            current_step=d29.time_step,
        )
        max_unpert_diff = float((logits_orig[unpert_group] - logits_pert[unpert_group]).abs().max().item())
        assert max_unpert_diff == 0.0, (
            f"CAUSAL ISOLATION VIOLATION: unperturbed target logits changed by {max_unpert_diff}!"
        )
        print(f"  Step 29 Target-Perturbation Isolation Check: max |diff(unperturbed)| = {max_unpert_diff:.1e} PASSED")

    del d29, model, logits, tx_repr, gate_w, logits_orig, logits_pert, pert_x_dict, tx_x_pert
    gc.collect()


def test_step_49_forward_and_memory(builder: CausalGraphBuilder) -> None:
    print("\n[4/5] Running In-Memory Step-49 Forward & Memory Check (no cache write, no training)...")
    t0 = time.time()
    d49 = builder.build_step_graph(step=49, compact_wallets=True, verify=True)
    build_t = time.time() - t0
    rss, peak = get_memory_mb()
    print(
        f"  Built Step 49 in {build_t:.2f}s | tx={tuple(d49['transaction'].x.shape)} "
        f"| wallet={tuple(d49['wallet'].x.shape)} | RSS={rss:.1f} MB | Peak={peak:.1f} MB"
    )

    torch.manual_seed(42)
    model = CausalTempFreqHGNN(
        tx_in_channels=CAUSAL_TX_FEATURE_DIM,
        wallet_in_channels=CAUSAL_WALLET_DIM,
        edge_types=list(d49.edge_types),
        hidden_channels=64,
        num_layers=2,
        dropout=0.3,
        freq_mode="adaptive_fft",
        use_time_encoder=True,
        time_dim=8,
    )
    model.eval()
    t1 = time.time()
    with torch.no_grad():
        logits, gate_w = model(
            d49.x_dict,
            d49.edge_index_dict,
            tx_time_step=d49["transaction"].time_step,
            current_step=d49.time_step,
            return_gate_weights=True,
        )
    fwd_t = time.time() - t1
    n_tx = d49["transaction"].num_nodes
    assert logits.shape == (n_tx,)
    assert gate_w.shape == (n_tx, 3)
    assert torch.isfinite(logits).all(), "Non-finite logits on Step 49!"
    assert torch.isfinite(gate_w).all(), "Non-finite gate weights on Step 49!"

    rss, peak = get_memory_mb()
    print(
        f"  Step 49 Eval Forward time: {fwd_t:.2f}s | Targets={int(d49['transaction'].target_known_mask.sum())} "
        f"| Finite=True | RSS={rss:.1f} MB | Peak={peak:.1f} MB"
    )
    print(f"  Mean 3-way gate weights (Step 49): {model.get_modality_weights()}")

    del d49, model, logits, gate_w
    gc.collect()


def test_baseline_cache_unchanged(cache_fp: str) -> None:
    print("\n[5/5] Verifying existing causal step cache fingerprint & read-only integrity...")
    current_fp = compute_cache_fingerprint(compact_wallets=True)
    assert current_fp == cache_fp, "Source/cache fingerprint changed!"
    assert (DEFAULT_STEP_CACHE_DIR / "causal_step_29.pt").exists()
    print(f"  Cache fingerprint verified unchanged: {current_fp[:16]}... PASSED")


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="There exist node types.*representations do not get updated.*",
    )
    print("=" * 78)
    print("STAGE 1 VERIFICATION: CausalTempFreqHGNN (READ-ONLY CHECKS)")
    print("=" * 78)

    test_cpu_fft_and_modules()

    builder = CausalGraphBuilder()
    cache_fp = compute_cache_fingerprint(compact_wallets=True)

    probe = builder.load_cached_step_graph(
        step=2,
        cache_dir=DEFAULT_STEP_CACHE_DIR,
        expected_fingerprint=cache_fp,
        compact_wallets=True,
        verify=False,
    )
    edge_types = list(probe.edge_types)
    del probe
    gc.collect()

    test_parameter_counts(edge_types)
    test_step_29_forward_backward_and_isolation(builder, cache_fp)
    test_step_49_forward_and_memory(builder)
    test_baseline_cache_unchanged(cache_fp)

    rss, peak = get_memory_mb()
    print("\n" + "=" * 78)
    print(f"ALL STAGE 1 CHECKS PASSED! Final RSS={rss:.1f} MB | Peak Working Set={peak:.1f} MB")
    print("=" * 78)


if __name__ == "__main__":
    main()
