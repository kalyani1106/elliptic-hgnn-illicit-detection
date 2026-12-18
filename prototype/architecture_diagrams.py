"""
Generates publication-grade system pipeline and model comparison PNG diagrams
for both the Streamlit prototype (`prototype/assets/`) and report (`report/assets/`).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def _draw_box(ax, x, y, w, h, text, fc="#EDF2F7", ec="#2D3748", tc="#1A202C", fs=9, bold=False):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.4,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
    )


def _arrow(ax, x1, y1, x2, y2, color="#2D3748", label=None, lx=None, ly=None, fs=8):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=color, lw=1.5),
    )
    if label:
        ax.text(
            lx if lx is not None else (x1 + x2) / 2,
            ly if ly is not None else (y1 + y2) / 2,
            label,
            ha="center",
            va="center",
            fontsize=fs,
            color=color,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
        )


def generate_system_pipeline_diagram(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.94,
        "Strictly Causal Pre-Step HGNN Detection Pipeline (Elliptic++)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#1A202C",
    )

    # Top row: Data -> Preprocessing -> Causal Features -> HeteroGraph -> HGNN -> Output
    _draw_box(ax, 0.02, 0.62, 0.14, 0.20, "1. Elliptic++ Raw\n203,769 Txs\n822,942 Wallets\n49 Time Steps", fc="#EBF8FF", ec="#2B6CB0", bold=True)
    _draw_box(ax, 0.19, 0.62, 0.15, 0.20, "2. Preprocessing\nLocal_1..93 Only\nTrain-Only Scaler\n(Steps 1–29)", fc="#E6FFFA", ec="#2C7A7B", bold=True)
    _draw_box(ax, 0.37, 0.62, 0.17, 0.20, "3. Causal Wallet\nFeatures (27-dim)\nStrictly t_prev < t\n0-vec if Unseen", fc="#FEFCBF", ec="#B7791F", bold=True)
    _draw_box(ax, 0.57, 0.62, 0.18, 0.20, "4. Causal Graph G(t)\nHistory (t_u < t)\nTarget (t_u == t)\nTarget out-deg = 0", fc="#FFF5F5", ec="#C53030", bold=True)
    _draw_box(ax, 0.78, 0.62, 0.20, 0.20, "5. HGNN & Classifier\n2-Layer AdaptiveRel\n+ Time2Vec / Haar / FFT\n-> Illicit Prob [0,1]", fc="#FAF5FF", ec="#6B46C1", bold=True)

    _arrow(ax, 0.16, 0.72, 0.19, 0.72)
    _arrow(ax, 0.34, 0.72, 0.37, 0.72)
    _arrow(ax, 0.54, 0.72, 0.57, 0.72)
    _arrow(ax, 0.75, 0.72, 0.78, 0.72)

    # Bottom panel: Heterogeneous Graph Schema & Causal Isolation Guarantee
    _draw_box(ax, 0.05, 0.10, 0.90, 0.40, "", fc="#F7FAFC", ec="#CBD5E0")
    ax.text(0.50, 0.46, "Strict Pre-Step Bipartite & Transaction-Flow Relation Schema at Step t", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#2D3748")

    _draw_box(ax, 0.09, 0.18, 0.20, 0.18, "Historical Txs\n(time < t)\n[N_hist, 93]", fc="#EDF2F7", ec="#4A5568", fs=9, bold=True)
    _draw_box(ax, 0.40, 0.18, 0.20, 0.18, "Historical Wallets\n(Compacted, t_prev < t)\n[N_w, 27]", fc="#FEFCBF", ec="#B7791F", fs=9, bold=True)
    _draw_box(ax, 0.71, 0.18, 0.20, 0.18, "Target Arrival Txs\n(time == t)\n[N_tgt, 93] out-deg=0", fc="#FED7D7", ec="#C53030", fs=9, bold=True)

    # Historical tx <-> Historical tx self loop arc note
    ax.text(0.19, 0.40, "tx_flow / rev_tx_flow (strictly < t)", ha="center", va="center", fontsize=8, color="#2B6CB0", fontweight="bold")
    _arrow(ax, 0.29, 0.29, 0.40, 0.29, color="#2C7A7B", label="outputs_to / rev_inputs_to (< t)", lx=0.345, ly=0.34, fs=7.5)
    _arrow(ax, 0.40, 0.23, 0.29, 0.23, color="#2C7A7B", label="inputs_to / rev_outputs_to (< t)", lx=0.345, ly=0.145, fs=7.5)
    _arrow(ax, 0.60, 0.27, 0.71, 0.27, color="#2F855A", label="inputs_to & rev_outputs_to (<= t)\n[Blocked in reverse: ZERO target->wallet]", lx=0.655, ly=0.36, fs=7.5)
    ax.text(0.81, 0.14, "Zero Target-to-Target Paths (1-hop & 2-hop = 0)", ha="center", va="center", fontsize=8, color="#C53030", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_model_architecture_diagram(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.5, 6.4), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        "Baseline AdaptiveRelationHGNN (E0) vs. Proposed CausalTempFreqHGNN (E1–E4)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#1A202C",
    )

    # Left half: Baseline E0
    _draw_box(ax, 0.02, 0.06, 0.34, 0.83, "", fc="#F7FAFC", ec="#4C72B0")
    ax.text(0.19, 0.85, "Baseline: AdaptiveRelationHGNN (E0)\n(95,179 Params)", ha="center", va="center", fontsize=10, fontweight="bold", color="#2B6CB0")
    _draw_box(ax, 0.04, 0.70, 0.14, 0.09, "Tx Raw\n93 -> 64", fc="#EBF8FF", ec="#2B6CB0", fs=8.5)
    _draw_box(ax, 0.20, 0.70, 0.14, 0.09, "Wallet Causal\n27 -> 64", fc="#FEFCBF", ec="#B7791F", fs=8.5)
    _draw_box(ax, 0.05, 0.49, 0.28, 0.14, "2x AdaptiveRelationConv\n(64 -> 64, LayerNorm + Skip)\nLayer- & Target-Specific Softmax", fc="#EDF2F7", ec="#4A5568", fs=8.5)
    _draw_box(ax, 0.05, 0.29, 0.28, 0.12, "Skip Concat [tx_h0 || tx_h2]\n(128 dims)", fc="#E6FFFA", ec="#2C7A7B", fs=8.5)
    _draw_box(ax, 0.08, 0.11, 0.22, 0.10, "MLP Classifier\n128 -> 32 -> 1 Logit", fc="#FED7D7", ec="#C53030", fs=8.5, bold=True)

    _arrow(ax, 0.11, 0.70, 0.14, 0.63)
    _arrow(ax, 0.27, 0.70, 0.24, 0.63)
    _arrow(ax, 0.19, 0.49, 0.19, 0.41)
    _arrow(ax, 0.19, 0.29, 0.19, 0.21)

    # Right half: Proposed CausalTempFreqHGNN (E1-E4)
    _draw_box(ax, 0.39, 0.06, 0.59, 0.83, "", fc="#FAF5FF", ec="#6B46C1")
    ax.text(0.685, 0.85, "Proposed: CausalTempFreqHGNN (E1–E4, up to 111,650 Params)", ha="center", va="center", fontsize=10, fontweight="bold", color="#553C9A")

    _draw_box(ax, 0.41, 0.70, 0.13, 0.09, "Raw Tx\n93 -> 64", fc="#EBF8FF", ec="#2B6CB0", fs=8.2)
    _draw_box(ax, 0.56, 0.68, 0.16, 0.13, "Module A (Freq/Feat)\nE2: Haar (93->95->64)\nE3: MLP (93->64->64)\nE4: FFT rfft/irfft", fc="#E6FFFA", ec="#2C7A7B", fs=7.8)
    _draw_box(ax, 0.74, 0.68, 0.13, 0.13, "Module B (Time)\nlag = t_cur - t_tx\nlog1p(lag)\nTime2Vec 8->64", fc="#FFF5F5", ec="#C53030", fs=7.8)
    _draw_box(ax, 0.88, 0.70, 0.09, 0.09, "Wallet\n27 -> 64\n(Same)", fc="#FEFCBF", ec="#B7791F", fs=7.8)

    _draw_box(ax, 0.43, 0.51, 0.42, 0.11, "Module C: Per-Node Normalized Softmax Gate\nLayerNorm per branch -> Softmax Gate [w_raw, w_freq, w_time] -> tx_h0 (64)", fc="#F0FFF4", ec="#2F855A", fs=8.2, bold=True)
    _draw_box(ax, 0.46, 0.34, 0.45, 0.11, "2x AdaptiveRelationConv (Reused Baseline Backbone, 64 -> 64)\nStrictly Pre-Step Edges (Target out-degree = 0)", fc="#EDF2F7", ec="#4A5568", fs=8.3)
    _draw_box(ax, 0.53, 0.12, 0.31, 0.13, "Skip Concat [tx_h0 || tx_h2] (128)\n-> MLP 128 -> 32 -> 1 Illicit Logit", fc="#FED7D7", ec="#C53030", fs=8.5, bold=True)

    _arrow(ax, 0.475, 0.70, 0.52, 0.62)
    _arrow(ax, 0.64, 0.68, 0.64, 0.62)
    _arrow(ax, 0.805, 0.68, 0.76, 0.62)
    _arrow(ax, 0.64, 0.51, 0.64, 0.45)
    _arrow(ax, 0.925, 0.70, 0.86, 0.45)
    _arrow(ax, 0.685, 0.34, 0.685, 0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    proto_assets = Path(__file__).resolve().parent / "assets"
    generate_system_pipeline_diagram(proto_assets / "system_pipeline_diagram.png")
    generate_model_architecture_diagram(proto_assets / "model_comparison_diagram.png")
    print("Generated diagrams under:", proto_assets)
