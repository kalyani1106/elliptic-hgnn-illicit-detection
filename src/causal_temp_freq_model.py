"""
Standalone Experimental Architecture: CausalTempFreqHGNN (Stage 1).

Integrates:
  - Module A (`AdaptiveFeatureTransform`): Learnable basis-aligned feature
    transformation with an optional pure-PyTorch CPU FFT/iFFT branch.
    Note: Treating latent channels with 1D FFT is an empirical representation
    hypothesis requiring ablation against MLP-only and Fixed Haar baselines;
    no claim is made that latent channels form physically ordered frequencies.
  - Fixed Haar Wavelet Baseline (`FixedHaarWaveletTransform`): Pure-PyTorch
    level-2 1D Haar discrete wavelet decomposition over raw transaction features
    for controlled comparison against ChronoWave-GNN-style fixed Haar transforms.
  - Module B (`CausalRelativeTemporalEncoder`): Strict causal relative-lag
    encoder computing `lag = current_step - transaction_time_step >= 0`,
    `log1p(lag)`, and an 8-dimensional Time2Vec representation.
  - Module C (`ModalityNormalizedGatedFusion`): Per-node normalized softmax
    gating (three-way over [raw, transformed, temporal] in the full model,
    generalized cleanly to active branches in ablations).

Design & Isolation Guarantees:
  - Preserves `src/hgnn_model.py` (`AdaptiveRelationHGNN`) completely untouched
    and reuses `AdaptiveRelationConv` directly for heterogeneous message passing.
  - All feature, frequency, temporal, and fusion transforms operate strictly
    row-wise per node using `LayerNorm` (never cross-node `BatchNorm`), so
    target nodes (`time_step == current_step`, `out_degree == 0`) remain
    completely isolated from peer target nodes and never update wallets.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hgnn_model import AdaptiveRelationConv, EdgeType


class AdaptiveFeatureTransform(nn.Module):
    """
    Module A: Learnable basis-aligned transaction feature transformation with an
    optional FFT-based spectral modulation branch.

    Hypothesis (to be tested via Stage 4 ablations):
      Elliptic Local_feature_1..93 are anonymized tabular features without an
      inherent sequential ordering. Projecting them into a learned latent basis
      (`tx_in_channels -> hidden_channels`) prior to optional FFT/iFFT filtering
      may reduce sensitivity to arbitrary raw column ordering compared with a
      fixed Haar transform over raw column indices.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        dropout: float = 0.3,
        use_fft: bool = True,
        num_spectral_bands: int = 2,
    ) -> None:
        super().__init__()
        if num_spectral_bands < 1:
            raise ValueError("num_spectral_bands must be >= 1.")

        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.use_fft = bool(use_fft)
        self.num_spectral_bands = int(num_spectral_bands)

        # Learnable basis alignment from raw input features into latent channels
        self.basis_align = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
        )

        if self.use_fft:
            self.freq_bins = hidden_channels // 2 + 1
            # Store real/imag spectral weights as float32 [B, freq_bins, 2]
            # for clean CPU AdamW optimization and serialization compatibility.
            init_spec = torch.zeros(
                self.num_spectral_bands, self.freq_bins, 2, dtype=torch.float32
            )
            # Initialize band 0 as near-low-pass (real=1 on lower half) and
            # subsequent bands with mild complementary/high-band coverage.
            split_idx = max(1, self.freq_bins // 2)
            init_spec[0, :split_idx, 0] = 1.0
            init_spec[0, split_idx:, 0] = 0.25
            for b in range(1, self.num_spectral_bands):
                init_spec[b, :split_idx, 0] = 0.25
                init_spec[b, split_idx:, 0] = 1.0
            self.spectral_weight = nn.Parameter(init_spec)

            self.post_transform = nn.Sequential(
                nn.Linear(hidden_channels * self.num_spectral_bands, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        else:
            self.spectral_weight = None
            self.post_transform = nn.Sequential(
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node feature tensor of shape [N, in_channels].
        Returns:
            Transformed tensor of shape [N, hidden_channels].
        """
        z = self.basis_align(x)  # [N, H]
        if not self.use_fft:
            return self.post_transform(z)

        # Row-wise 1D real FFT along latent channel axis (zero cross-node mixing)
        z_spec = torch.fft.rfft(z, dim=-1)  # [N, freq_bins], complex64
        complex_mask = torch.view_as_complex(self.spectral_weight)  # [B, freq_bins]
        filtered_spec = z_spec.unsqueeze(1) * complex_mask.unsqueeze(0)  # [N, B, freq_bins]
        z_bands = torch.fft.irfft(
            filtered_spec, n=self.hidden_channels, dim=-1
        )  # [N, B, H]
        z_cat = z_bands.reshape(x.shape[0], self.num_spectral_bands * self.hidden_channels)
        return self.post_transform(z_cat)


class FixedHaarWaveletTransform(nn.Module):
    """
    Fixed Level-2 1D Haar DWT baseline in pure PyTorch (zero external pywt dependency).

    Decomposes each node's raw feature vector independently along its feature axis
    using fixed orthonormal Haar filters ([1, 1]/sqrt(2) and [1, -1]/sqrt(2)) at
    levels 1 and 2, with boundary replication padding when an intermediate length
    is odd, then projects concatenated [cA2, cD2, cD1] to `hidden_channels`.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if in_channels < 2:
            raise ValueError("in_channels must be >= 2 for level-2 Haar DWT.")

        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)

        l1_len = (self.in_channels + 1) // 2
        l2_len = (l1_len + 1) // 2
        self.haar_coeff_dim = l2_len + l2_len + l1_len  # cA2 + cD2 + cD1

        self.register_buffer("inv_sqrt2", torch.tensor(1.0 / math.sqrt(2.0), dtype=torch.float32))
        self.proj = nn.Sequential(
            nn.Linear(self.haar_coeff_dim, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _haar_step(x: torch.Tensor, scale: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-1] % 2 != 0:
            # Replicate boundary value instead of zero-padding to avoid artificial edge steps
            x = F.pad(x.unsqueeze(1), (0, 1), mode="replicate").squeeze(1)
        pairs = x.view(x.shape[0], x.shape[-1] // 2, 2)
        approx = (pairs[..., 0] + pairs[..., 1]) * scale
        detail = (pairs[..., 0] - pairs[..., 1]) * scale
        return approx, detail

    def decompose(self, x: torch.Tensor) -> torch.Tensor:
        """Return concatenated level-2 Haar coefficients [cA2, cD2, cD1]."""
        ca1, cd1 = self._haar_step(x, self.inv_sqrt2)
        ca2, cd2 = self._haar_step(ca1, self.inv_sqrt2)
        return torch.cat([ca2, cd2, cd1], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coeffs = self.decompose(x)
        return self.proj(coeffs)


class CausalRelativeTemporalEncoder(nn.Module):
    """
    Module B: Strictly Causal Relative-Lag Time2Vec Encoder.

    Computes `lag = current_step - transaction_time_step >= 0` for each node
    in the step-t causal graph, applies `log1p(lag)` compression, maps into an
    8-dimensional Time2Vec embedding (1 linear recency term + 7 periodic sin
    components), and projects to `hidden_channels`.

    Using relative lag rather than absolute `time_step` guarantees translation
    invariance across chronological splits (steps 1-29 vs 30-39 vs 40-49) and
    explicitly distinguishes arriving target nodes (`lag == 0`) from recent bursts
    (`lag == 1..2`) and older historical transactions (`lag >> 2`).
    """

    def __init__(
        self,
        hidden_channels: int = 64,
        time_dim: int = 8,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if time_dim < 2:
            raise ValueError("time_dim must be >= 2 (1 linear + >=1 periodic components).")

        self.hidden_channels = int(hidden_channels)
        self.time_dim = int(time_dim)
        self.num_periodic = self.time_dim - 1

        # Linear Time2Vec component parameters
        self.w_linear = nn.Parameter(torch.tensor([[1.0]], dtype=torch.float32))
        self.b_linear = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        # Periodic Time2Vec frequencies initialized on geometric log-scales
        freqs = torch.exp(
            torch.linspace(0.0, math.log(16.0), self.num_periodic, dtype=torch.float32)
        ).unsqueeze(0)  # [1, time_dim - 1]
        self.w_periodic = nn.Parameter(freqs)
        self.b_periodic = nn.Parameter(torch.zeros(1, self.num_periodic, dtype=torch.float32))

        self.proj = nn.Sequential(
            nn.Linear(self.time_dim, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def encode_time2vec(
        self,
        tx_time_step: torch.Tensor,
        current_step: int,
    ) -> torch.Tensor:
        """Return [N_tx, time_dim] Time2Vec representation of log1p(lag)."""
        lag = (int(current_step) - tx_time_step).to(torch.float32)
        if torch.any(lag < 0):
            min_lag = float(lag.min().item())
            raise ValueError(
                f"CAUSAL VIOLATION: negative relative lag ({min_lag}) detected at step {current_step}."
            )
        tau = torch.log1p(lag).unsqueeze(-1)  # [N_tx, 1]
        v_lin = tau * self.w_linear + self.b_linear  # [N_tx, 1]
        v_per = torch.sin(tau * self.w_periodic + self.b_periodic)  # [N_tx, time_dim - 1]
        return torch.cat([v_lin, v_per], dim=-1)

    def forward(
        self,
        tx_time_step: torch.Tensor,
        current_step: int,
    ) -> torch.Tensor:
        t2v = self.encode_time2vec(tx_time_step=tx_time_step, current_step=current_step)
        return self.proj(t2v)


class ModalityNormalizedGatedFusion(nn.Module):
    """
    Module C: Per-Node Normalized Softmax Gated Fusion.

    Applies branch-specific `LayerNorm` to each active modality representation
    (`[raw, transformed, temporal]` in the full 3-way model), predicts per-node
    softmax weights summing to 1.0 across active branches, computes the weighted
    sum, and applies a final `LayerNorm`. All operations act strictly per node
    along the feature dimension (zero cross-node mixing).
    """

    def __init__(
        self,
        branch_names: List[str],
        hidden_channels: int = 64,
    ) -> None:
        super().__init__()
        if len(branch_names) < 2:
            raise ValueError("ModalityNormalizedGatedFusion requires at least 2 branches.")

        self.branch_names = list(branch_names)
        self.num_branches = len(self.branch_names)
        self.hidden_channels = int(hidden_channels)

        self.branch_norms = nn.ModuleDict({
            name: nn.LayerNorm(hidden_channels) for name in self.branch_names
        })
        self.gate_proj = nn.Linear(
            hidden_channels * self.num_branches, self.num_branches
        )
        # Initialize gate_proj bias to 0 so initial softmax weights are uniform (1/K)
        nn.init.zeros_(self.gate_proj.bias)
        self.out_norm = nn.LayerNorm(hidden_channels)

        self._last_gate_weights: Optional[torch.Tensor] = None

    def forward(
        self, branch_dict: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            branch_dict: Mapping branch_name -> tensor of shape [N, hidden_channels].
        Returns:
            fused: [N, hidden_channels]
            weights: [N, num_branches] per-node softmax weights summing to 1.0.
        """
        normed = [self.branch_norms[name](branch_dict[name]) for name in self.branch_names]
        cat = torch.cat(normed, dim=-1)  # [N, K * H]
        weights = torch.softmax(self.gate_proj(cat), dim=-1)  # [N, K]
        stacked = torch.stack(normed, dim=1)  # [N, K, H]
        fused = (weights.unsqueeze(-1) * stacked).sum(dim=1)  # [N, H]
        fused = self.out_norm(fused)

        self._last_gate_weights = weights.detach()
        return fused, weights

    def get_last_mean_weights(self) -> Optional[Dict[str, float]]:
        if self._last_gate_weights is None:
            return None
        means = self._last_gate_weights.mean(dim=0).cpu().tolist()
        return {name: float(w) for name, w in zip(self.branch_names, means)}


class CausalTempFreqHGNN(nn.Module):
    """
    Causal Temporal-Frequency Heterogeneous Graph Neural Network (Stage 1).

    Preserves the baseline `AdaptiveRelationConv` message-passing backbone and
    unchanged `wallet` encoder (`27 -> hidden_channels`), while augmenting the
    `transaction` pre-message-passing encoder with:
      - `raw` transaction projection (`93 -> H`)
      - Module A (`freq_mode` in {'adaptive_fft', 'adaptive_mlp', 'fixed_haar', 'none'})
      - Module B (`use_time_encoder=True` -> causal `log1p(lag)` 8-dim Time2Vec -> H)
      - Module C (3-way normalized softmax gated fusion over active branches)
    """

    VALID_FREQ_MODES = ("adaptive_fft", "adaptive_mlp", "fixed_haar", "none")

    def __init__(
        self,
        tx_in_channels: int,
        wallet_in_channels: int,
        edge_types: List[EdgeType],
        hidden_channels: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        sage_aggr: str = "mean",
        use_residual: bool = True,
        use_skip_input: bool = True,
        freq_mode: str = "adaptive_fft",
        use_time_encoder: bool = True,
        time_dim: int = 8,
        num_spectral_bands: int = 2,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")
        if freq_mode not in self.VALID_FREQ_MODES:
            raise ValueError(
                f"freq_mode must be one of {self.VALID_FREQ_MODES}, got '{freq_mode}'."
            )

        self.tx_in_channels = int(tx_in_channels)
        self.wallet_in_channels = int(wallet_in_channels)
        self.edge_types = list(edge_types)
        self.hidden_channels = int(hidden_channels)
        self.num_layers = int(num_layers)
        self.dropout_rate = float(dropout)
        self.sage_aggr = sage_aggr
        self.use_residual = bool(use_residual)
        self.use_skip_input = bool(use_skip_input)
        self.freq_mode = freq_mode
        self.use_time_encoder = bool(use_time_encoder)
        self.time_dim = int(time_dim)

        # Unchanged wallet input projection: 27 -> hidden_channels
        self.wallet_proj = nn.Sequential(
            nn.Linear(wallet_in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Raw transaction branch
        self.raw_tx_proj = nn.Sequential(
            nn.Linear(tx_in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Module A (optional adaptive / fixed-Haar feature transform)
        if freq_mode == "adaptive_fft":
            self.freq_encoder: Optional[nn.Module] = AdaptiveFeatureTransform(
                in_channels=tx_in_channels,
                hidden_channels=hidden_channels,
                dropout=dropout,
                use_fft=True,
                num_spectral_bands=num_spectral_bands,
            )
        elif freq_mode == "adaptive_mlp":
            self.freq_encoder = AdaptiveFeatureTransform(
                in_channels=tx_in_channels,
                hidden_channels=hidden_channels,
                dropout=dropout,
                use_fft=False,
            )
        elif freq_mode == "fixed_haar":
            self.freq_encoder = FixedHaarWaveletTransform(
                in_channels=tx_in_channels,
                hidden_channels=hidden_channels,
                dropout=dropout,
            )
        else:
            self.freq_encoder = None

        # Module B (optional causal relative-lag Time2Vec encoder)
        if self.use_time_encoder:
            self.time_encoder: Optional[CausalRelativeTemporalEncoder] = (
                CausalRelativeTemporalEncoder(
                    hidden_channels=hidden_channels,
                    time_dim=time_dim,
                    dropout=dropout,
                )
            )
        else:
            self.time_encoder = None

        # Module C (per-node normalized softmax gated fusion when >= 2 branches active)
        active_branches = ["raw"]
        if self.freq_encoder is not None:
            active_branches.append("freq")
        if self.time_encoder is not None:
            active_branches.append("time")
        self.active_branches = active_branches

        if len(active_branches) >= 2:
            self.fusion: Optional[ModalityNormalizedGatedFusion] = (
                ModalityNormalizedGatedFusion(
                    branch_names=active_branches,
                    hidden_channels=hidden_channels,
                )
            )
        else:
            self.fusion = None

        # Reuse baseline AdaptiveRelationConv directly (no copy/duplication)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.layer_target_types: List[List[str]] = []

        for layer_idx in range(num_layers):
            is_last = layer_idx == (num_layers - 1)
            layer_edge_types = (
                [et for et in self.edge_types if et[2] == "transaction"]
                if is_last
                else self.edge_types
            )
            if not layer_edge_types:
                raise ValueError("Final layer has no edge types targeting 'transaction'.")

            self.convs.append(
                AdaptiveRelationConv(
                    edge_types=layer_edge_types,
                    hidden_channels=hidden_channels,
                    sage_aggr=sage_aggr,
                )
            )
            target_types = ["transaction"] if is_last else ["transaction", "wallet"]
            self.layer_target_types.append(target_types)
            self.norms.append(
                nn.ModuleDict({
                    nt: nn.LayerNorm(hidden_channels) for nt in target_types
                })
            )

        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        clf_in_dim = hidden_channels * 2 if use_skip_input else hidden_channels
        clf_mid_dim = max(hidden_channels // 2, 16)
        self.classifier = nn.Sequential(
            nn.Linear(clf_in_dim, clf_mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(clf_mid_dim, 1),
        )

    def get_relation_weights(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Return layer-by-layer learned softmax relation weights per target node type."""
        return {
            f"layer_{idx}": conv.get_weights_dict()
            for idx, conv in enumerate(self.convs)
        }

    def get_modality_weights(self) -> Optional[Dict[str, float]]:
        """Return mean modality softmax gate weights from the last forward pass."""
        if self.fusion is None:
            return None
        return self.fusion.get_last_mean_weights()

    def encode_transactions_pre_mp(
        self,
        tx_x: torch.Tensor,
        tx_time_step: Optional[torch.Tensor] = None,
        current_step: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode transaction nodes independently prior to message passing."""
        h_raw = self.raw_tx_proj(tx_x)
        if self.fusion is None:
            return h_raw, None

        branches: Dict[str, torch.Tensor] = {"raw": h_raw}
        if self.freq_encoder is not None:
            branches["freq"] = self.freq_encoder(tx_x)
        if self.time_encoder is not None:
            if tx_time_step is None or current_step is None:
                raise ValueError(
                    "tx_time_step and current_step are required when use_time_encoder=True."
                )
            branches["time"] = self.time_encoder(
                tx_time_step=tx_time_step, current_step=int(current_step)
            )

        fused, gate_weights = self.fusion(branches)
        return fused, gate_weights

    def encode(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
        tx_time_step: Optional[torch.Tensor] = None,
        current_step: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        tx_h0, gate_weights = self.encode_transactions_pre_mp(
            tx_x=x_dict["transaction"],
            tx_time_step=tx_time_step,
            current_step=current_step,
        )
        w_h0 = self.wallet_proj(x_dict["wallet"])

        h_0 = {"transaction": tx_h0, "wallet": w_h0}
        h = dict(h_0)

        for conv, norm_dict, target_types in zip(
            self.convs, self.norms, self.layer_target_types
        ):
            out = conv(h, edge_index_dict)
            next_h: Dict[str, torch.Tensor] = {}

            for node_type in target_types:
                msg = out.get(node_type, h[node_type])
                msg = norm_dict[node_type](msg)
                if self.use_residual:
                    msg = msg + h[node_type]
                msg = self.act(msg)
                msg = self.dropout(msg)
                next_h[node_type] = msg

            h = next_h

        return h_0["transaction"], h, gate_weights

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
        tx_time_step: Optional[torch.Tensor] = None,
        current_step: Optional[int] = None,
        return_embeddings: bool = False,
        return_gate_weights: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, ...]:
        """Compute raw binary classification logits of shape [num_transactions]."""
        tx_h0, h_dict, gate_weights = self.encode(
            x_dict=x_dict,
            edge_index_dict=edge_index_dict,
            tx_time_step=tx_time_step,
            current_step=current_step,
        )
        tx_h = h_dict["transaction"]

        if self.use_skip_input:
            tx_repr = torch.cat([tx_h0, tx_h], dim=-1)
        else:
            tx_repr = tx_h

        logits = self.classifier(tx_repr).squeeze(-1)

        if return_embeddings and return_gate_weights:
            return logits, tx_repr, gate_weights
        if return_embeddings:
            return logits, tx_repr
        if return_gate_weights:
            return logits, gate_weights
        return logits
