"""
Report Assets & Editable DOCX + Markdown Builder for Vignan's IV-Year Sec-C Batch-8.

Strictly follows the supplied 2-page report template structure, preserving all
team/guide details, exact section ordering/numbering, word-count constraints, and
strict research-integrity distinctions (Seed-42 Val vs Completed/Pending Multi-Seed
vs Held-out Test vs Legacy Benchmark Track).

Generates:
  - report/assets/ (diagrams, copied experiment charts, prototype input/output visuals)
  - report/HGNN_Batch8_Project_Report.md
  - report/HGNN_Batch8_Project_Report.docx (pure stdlib OOXML generator, zero extra packages)
"""

from __future__ import annotations

import json
import shutil
import struct
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROTO_ASSETS = ROOT / "prototype" / "assets"
STAGE4_DIR = ROOT / "results" / "stage4_ablation"
MULTISEED_DIR = ROOT / "results" / "stage4_multiseed"
VIZ_DIR = ROOT / "visualizations"
REPORT_DIR = Path(__file__).resolve().parent
REPORT_ASSETS = REPORT_DIR / "assets"


# ----------------------------------------------------------------------
# 1. Exact Template Text with Verified Word Counts
# ----------------------------------------------------------------------
PROJECT_TITLE = (
    "Causal Temporal-Frequency Heterogeneous Graph Neural Network for "
    "Illicit Cryptocurrency Transaction Detection"
)  # 11 words (limit: 8-14)

ABSTRACT_TEXT = (
    "Detecting illicit activity on Bitcoin transaction networks is critical for anti-money laundering "
    "(AML), yet existing graph benchmarks frequently suffer from temporal data leakage via static "
    "full-horizon wallet statistics, descendant-contaminated aggregate features, and non-causal "
    "transductive splits. This project develops a strictly causal Heterogeneous Graph Neural Network "
    "(HGNN) over the Elliptic++ dataset (203,769 transactions and 822,942 wallets across 49 discrete "
    "time steps). Using only intrinsic Local_feature_1–93 transaction attributes and 27 newly "
    "engineered point-in-time wallet behavioral features aggregated strictly prior to each prediction "
    "step (t_prev < t), we construct pre-step target-isolated heterogeneous graphs where arriving "
    "target transactions maintain zero out-degree. Extending the AdaptiveRelationHGNN baseline (E0), "
    "we introduce CausalTempFreqHGNN incorporating a causal relative-lag Time2Vec encoder, feature "
    "transformations (fixed level-2 Haar wavelet, adaptive MLP, and basis-aligned FFT), and per-node "
    "normalized softmax gating trained with Binary Focal Loss on chronological steps 1–29. On "
    "validation steps 30–39, E2 (Fixed Haar + Time2Vec + 3-way Gate) improves PR-AUC from 0.9291 "
    "(E0) to 0.9408 and F1 from 0.8862 to 0.9013, while multi-seed evaluations for E1, E2, and E4 "
    "remain in progress alongside a locally deployable Streamlit prototype."
)

KEYWORDS_LIST = [
    "Illicit Cryptocurrency Detection",
    "Heterogeneous Graph Neural Networks",
    "Temporal-Frequency Learning",
    "Causal Graph Evaluation",
    "Elliptic++ Dataset",
]

INTRO_TEXT = (
    "Cryptocurrency blockchains record pseudonymous value transfers whose rapid cross-address "
    "layering challenges conventional rule-based anti-money laundering (AML) monitoring. While tabular "
    "classifiers evaluate transactions in isolation and homogeneous transaction-flow Graph Neural "
    "Networks (GNNs) overlook wallet-sharing behavior, prior Elliptic++ graph pipelines often "
    "incorporate non-causal hindsight information—including full-horizon wallet summaries, "
    "within-step descendant aggregate features, and bidirectional future-window message passing. "
    "Because operational AML triage must score incoming transactions strictly from pre-arrival "
    "evidence without seeing future peer transfers, realistic evaluation requires strict temporal "
    "isolation. This project implements a point-in-time causal HGNN framework integrating historical "
    "wallet context, relative-lag temporal encodings, and multi-scale feature transformations to "
    "deliver leak-free, interpretable illicit transaction risk scoring alongside an interactive "
    "presentation prototype."
)

LIT_REVIEW_TEXT = (
    "Weber et al. [1] introduced the Elliptic Bitcoin transaction graph and benchmarked Random "
    "Forest, Graph Convolutional Networks (GCN), and EvolveGCN, while Elmougy and Liu [2] expanded "
    "the dataset to Elliptic++ with 822,942 wallet nodes and bipartite incidence links. Foundational "
    "inductive and heterogeneous architectures—including GraphSAGE [4], R-GCN [6], HAN [7], HGT [8], "
    "TGAT [10], and TransformerConv [11]—demonstrated strong neighborhood aggregation over typed "
    "graphs, supported by Focal Loss [13] and decoupled AdamW optimization [15] for imbalanced "
    "detection. Recently, Lin et al. [16] proposed ChronoWave-GNN combining level-2 Haar Discrete "
    "Wavelet Transforms, sinusoidal time encodings, and normalization-aware fusion over TransformerConv "
    "on Elliptic. However, ChronoWave-GNN evaluates a stratified 80/10/10 split with "
    "non-reproducible architectural specifications, and standard Elliptic++ features embed "
    "full-horizon leakage, motivating our strictly causal heterogeneous temporal-frequency formulation."
)

CONCLUSIONS_TEXT = (
    "This project established a strictly verified causal pre-step evaluation framework for "
    "illicit Bitcoin transaction detection on Elliptic++, eliminating full-horizon wallet leakage, "
    "descendant aggregate contamination, and target-to-target message passing. Controlled Seed-42 "
    "ablations on validation steps 30–39 show that adding causal relative-lag Time2Vec (E1) and "
    "fixed level-2 Haar wavelet gating (E2) raises PR-AUC from 0.9291 to 0.9408 and F1 from "
    "0.8862 to 0.9013 within a 3.8 GB CPU RAM envelope. Key limitations include severe Step 43–49 "
    "distribution-shift recall collapse on held-out causal test baseline E0, lack of sub-step "
    "ordering, and pending multi-seed runs for E1, E2, and E4. Future work comprises completing "
    "multi-seed runs, held-out test evaluation, probability calibration under concept drift, and "
    "timestamped wallet-to-wallet edges."
)


def _assert_word_counts() -> Dict[str, int]:
    counts = {
        "Project Title": len(PROJECT_TITLE.split()),
        "Abstract": len(ABSTRACT_TEXT.split()),
        "Keywords": len(KEYWORDS_LIST),
        "1. Introduction": len(INTRO_TEXT.split()),
        "2. Literature Review": len(LIT_REVIEW_TEXT.split()),
        "7. Conclusions": len(CONCLUSIONS_TEXT.split()),
    }
    assert 8 <= counts["Project Title"] <= 14, counts
    assert 150 <= counts["Abstract"] <= 200, counts
    assert 3 <= counts["Keywords"] <= 6, counts
    assert 100 <= counts["1. Introduction"] <= 150, counts
    assert 100 <= counts["2. Literature Review"] <= 150, counts
    assert 80 <= counts["7. Conclusions"] <= 120, counts
    return counts


# ----------------------------------------------------------------------
# 2. Prototype Sample Input/Output Visuals for Section 6 Bullets
# ----------------------------------------------------------------------
def _generate_prototype_sample_figures() -> None:
    REPORT_ASSETS.mkdir(parents=True, exist_ok=True)

    # Copy architecture & verified result charts into report/assets/
    shutil.copy2(PROTO_ASSETS / "system_pipeline_diagram.png", REPORT_ASSETS / "system_pipeline_diagram.png")
    shutil.copy2(PROTO_ASSETS / "model_comparison_diagram.png", REPORT_ASSETS / "model_comparison_diagram.png")
    shutil.copy2(STAGE4_DIR / "stage4_convergence_curves.png", REPORT_ASSETS / "stage4_convergence_curves.png")
    shutil.copy2(STAGE4_DIR / "stage4_ablation_metrics_comparison.png", REPORT_ASSETS / "stage4_ablation_metrics_comparison.png")
    shutil.copy2(VIZ_DIR / "04_step43_distribution_shift_diagnostics.png", REPORT_ASSETS / "step43_distribution_shift_diagnostics.png")

    # Input Sample Visual (based on verified Section F validation transaction txId=235811788 at Step 30)
    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.02, 0.05), 0.96, 0.90, boxstyle="round,pad=0.01", fc="#F7FAFC", ec="#CBD5E0", lw=1.2))
    ax.text(0.50, 0.89, "Streamlit Prototype Input Screen (Section F: Validation Transaction Lookup)", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1A202C")

    ax.add_patch(FancyBboxPatch((0.05, 0.62), 0.28, 0.19, boxstyle="round,pad=0.008", fc="#EBF8FF", ec="#3182CE", lw=1.0))
    ax.text(0.19, 0.715, "Selected Model Checkpoint\nE2: Fixed Haar + Time2Vec\n(results/stage4_ablation/E2...)", ha="center", va="center", fontsize=8.5, color="#1A202C")

    ax.add_patch(FancyBboxPatch((0.36, 0.62), 0.28, 0.19, boxstyle="round,pad=0.008", fc="#E6FFFA", ec="#2C7A7B", lw=1.0))
    ax.text(0.50, 0.715, "Target Validation Snapshot\ncausal_step_30.pt\n123,287 txs | 482,733 wallets", ha="center", va="center", fontsize=8.5, color="#1A202C")

    ax.add_patch(FancyBboxPatch((0.67, 0.62), 0.28, 0.19, boxstyle="round,pad=0.008", fc="#FEFCBF", ec="#B7791F", lw=1.0))
    ax.text(0.81, 0.715, "Queried Transaction\ntxId: 235811788\nStep: 30 | lag = 0", ha="center", va="center", fontsize=8.5, color="#1A202C", fontweight="bold")

    ax.add_patch(FancyBboxPatch((0.05, 0.12), 0.90, 0.43, boxstyle="round,pad=0.01", fc="white", ec="#A0AEC0", lw=1.0))
    ax.text(0.50, 0.48, "Permitted Causal Pre-Step Input Tensors Passed to Model", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#2D3748")
    ax.text(
        0.08,
        0.30,
        "- Transaction Features: 93 normalized Local_feature_1..93 values (zero Aggregate_feature_1..72, zero labels)\n"
        "- Temporal Input: tx_time_step = 30 -> relative lag = 30 - 30 = 0 for target; lag >= 1 for prior context\n"
        "- 1-Hop Causal Wallet Context: 2 linked historical wallets (t_prev < 30), 27 causal behavioral dimensions each\n"
        "- Graph Isolation Constraint: Target out_degree == 0 across all 6 relation edge tensors",
        ha="left",
        va="center",
        fontsize=8.3,
        color="#2D3748",
    )
    fig.tight_layout()
    fig.savefig(REPORT_ASSETS / "prototype_input_preview.png", bbox_inches="tight")
    plt.close(fig)

    # Output Sample Visual (actual live inference values recorded from task-887)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=180, gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.add_patch(FancyBboxPatch((0.02, 0.05), 0.96, 0.90, boxstyle="round,pad=0.01", fc="#F0FFF4", ec="#2F855A", lw=1.3))
    ax1.text(0.50, 0.87, "Live Checkpoint Inference Output (txId: 235811788)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#22543D")
    ax1.text(
        0.08,
        0.52,
        "Inference Mode:  REAL_CHECKPOINT_INFERENCE\n"
        "Model Variant:   E2 (Fixed Haar + Time2Vec + 3-way Gate)\n"
        "Validation Step: 30 (123,287 txs | 482,733 wallets)\n"
        "Predicted Class: ILLICIT (Threshold = 0.69)\n"
        "P(Illicit):      0.9604\n"
        "Ground Truth:    Illicit (Correctly Detected)\n"
        "Linked Wallets:  2 strictly historical wallets (t_prev < 30)",
        ha="left",
        va="center",
        fontsize=8.7,
        family="monospace",
        color="#1A202C",
    )

    branches = ["Raw (93->64)", "Fixed Haar (95->64)", "Time2Vec (lag=0)"]
    weights = [0.1774, 0.8070, 0.0156]
    bars = ax2.bar(branches, weights, color=["#4C72B0", "#55A868", "#DD8452"], width=0.52)
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("Softmax Gate Weight")
    ax2.set_title("Per-Node 3-Way Gate Weights (txId: 235811788)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, weights):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.4f}", ha="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(REPORT_ASSETS / "prototype_output_preview.png", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# 3. Pure-Stdlib Editable OOXML (.docx) Generator with Embedded Figures
# ----------------------------------------------------------------------
def _png_dimensions(path: Path) -> Tuple[int, int]:
    with open(path, "rb") as f:
        header = f.read(24)
    w, h = struct.unpack(">II", header[16:24])
    return int(w), int(h)


class SimpleDocxBuilder:
    """Minimal, specification-compliant WordprocessingML (.docx) builder."""

    def __init__(self) -> None:
        self.body_elements: List[str] = []
        self.images: List[Tuple[str, Path, int, int]] = []  # (rId, path, cx_emu, cy_emu)

    def add_paragraph(
        self,
        text: str,
        bold: bool = False,
        italic: bool = False,
        font_size_pt: int = 11,
        align: str = "left",
        space_before_pt: int = 0,
        space_after_pt: int = 6,
        color_hex: str = "000000",
    ) -> None:
        sz = font_size_pt * 2
        b_xml = "<w:b/>" if bold else ""
        i_xml = "<w:i/>" if italic else ""
        jc_xml = f'<w:jc w:val="{align}"/>' if align in ("center", "right", "both") else ""
        p = (
            f"<w:p><w:pPr>{jc_xml}"
            f'<w:spacing w:before="{space_before_pt*20}" w:after="{space_after_pt*20}" w:line="276" w:lineRule="auto"/>'
            f"</w:pPr>"
            f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
            f'{b_xml}{i_xml}<w:color w:val="{color_hex}"/><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
        )
        self.body_elements.append(p)

    def add_label_value_paragraph(
        self, label: str, value: str, font_size_pt: int = 11, space_after_pt: int = 6
    ) -> None:
        sz = font_size_pt * 2
        p = (
            f"<w:p><w:pPr>"
            f'<w:spacing w:before="40" w:after="{space_after_pt*20}" w:line="276" w:lineRule="auto"/>'
            f"</w:pPr>"
            f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
            f'<w:b/><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(label)}</w:t></w:r>'
            f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
            f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(value)}</w:t></w:r></w:p>'
        )
        self.body_elements.append(p)

    def add_heading(self, text: str, level: int = 1) -> None:
        size = 13 if level == 1 else 11
        before = 240 if level == 1 else 140
        p = (
            f"<w:p><w:pPr>"
            f'<w:spacing w:before="{before}" w:after="100" w:line="276" w:lineRule="auto"/>'
            f"<w:keepNext/></w:pPr>"
            f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
            f'<w:b/><w:color w:val="1A365D"/><w:sz w:val="{size*2}"/><w:szCs w:val="{size*2}"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
        )
        self.body_elements.append(p)

    def add_bullet(self, lead_bold: str, text: str, font_size_pt: int = 11) -> None:
        sz = font_size_pt * 2
        p = (
            f"<w:p><w:pPr>"
            f'<w:ind w:left="420" w:hanging="220"/>'
            f'<w:spacing w:before="20" w:after="80" w:line="276" w:lineRule="auto"/>'
            f"</w:pPr>"
            f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
            f'<w:b/><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
            f'<w:t xml:space="preserve">• {escape(lead_bold)}</w:t></w:r>'
            f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
            f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
        )
        self.body_elements.append(p)

    def add_table(self, headers: List[str], rows: List[List[str]], font_size_pt: int = 9) -> None:
        sz = font_size_pt * 2
        tbl_parts = [
            "<w:tbl><w:tblPr>"
            '<w:tblW w:w="9360" w:type="dxa"/>'
            "<w:tblBorders>"
            '<w:top w:val="single" w:sz="6" w:space="0" w:color="4A5568"/>'
            '<w:left w:val="single" w:sz="6" w:space="0" w:color="4A5568"/>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="4A5568"/>'
            '<w:right w:val="single" w:sz="6" w:space="0" w:color="4A5568"/>'
            '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E0"/>'
            '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CBD5E0"/>'
            "</w:tblBorders>"
            '<w:tblCellMar><w:top w:w="70" w:type="dxa"/><w:left w:w="100" w:type="dxa"/>'
            '<w:bottom w:w="70" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar>'
            "</w:tblPr>"
        ]
        all_rows = [headers] + rows
        for r_idx, r_vals in enumerate(all_rows):
            is_hdr = r_idx == 0
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="EBF8FF"/>' if is_hdr else ""
            b_tag = "<w:b/>" if is_hdr else ""
            cells_xml = []
            for cell_txt in r_vals:
                cells_xml.append(
                    f"<w:tc><w:tcPr>{shd}</w:tcPr>"
                    f"<w:p><w:pPr><w:spacing w:before=\"0\" w:after=\"0\"/></w:pPr>"
                    f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
                    f'{b_tag}<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
                    f'<w:t xml:space="preserve">{escape(str(cell_txt))}</w:t></w:r></w:p></w:tc>'
                )
            hdr_prop = "<w:tblHeader/>" if is_hdr else ""
            tbl_parts.append(f"<w:tr><w:trPr>{hdr_prop}<w:cantSplit/></w:trPr>{''.join(cells_xml)}</w:tr>")
        tbl_parts.append("</w:tbl>")
        self.body_elements.append("".join(tbl_parts))
        self.add_paragraph("", font_size_pt=6, space_after_pt=4)

    def add_image(self, img_path: Path, caption: str, width_inches: float = 6.2) -> None:
        w_px, h_px = _png_dimensions(img_path)
        cx_emu = int(width_inches * 914400)
        cy_emu = int(cx_emu * (h_px / max(w_px, 1)))
        idx = len(self.images) + 1
        rid = f"rIdImg{idx}"
        self.images.append((rid, img_path, cx_emu, cy_emu))

        img_p = (
            '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="80" w:after="40"/><w:keepNext/></w:pPr>'
            "<w:r><w:drawing>"
            '<wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx_emu}" cy="{cy_emu}"/>'
            f'<wp:docPr id="{idx}" name="Picture {idx}"/>'
            "<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect=\"1\"/></wp:cNvGraphicFramePr>"
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            "<pic:pic><pic:nvPicPr>"
            f'<pic:cNvPr id="{idx}" name="{escape(img_path.name)}"/>'
            "<pic:cNvPicPr/></pic:nvPicPr>"
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            "<pic:spPr><a:xfrm><a:off x=\"0\" y=\"0\"/>"
            f'<a:ext cx="{cx_emu}" cy="{cy_emu}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
        )
        self.body_elements.append(img_p)
        self.add_paragraph(caption, italic=True, font_size_pt=9.5, align="center", space_after_pt=8)

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>"
        )
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="word/document.xml"/>'
            "</Relationships>"
        )
        doc_rels_items = [
            f'<Relationship Id="{rid}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            f'Target="media/img_{i + 1}_{p.name}"/>'
            for i, (rid, p, _, _) in enumerate(self.images)
        ]
        doc_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{''.join(doc_rels_items)}"
            "</Relationships>"
        )
        sect_pr = (
            '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" w:header="720" w:footer="720"/>'
            "</w:sectPr>"
        )
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document '
            'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f"<w:body>{''.join(self.body_elements)}{sect_pr}</w:body></w:document>"
        )

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("word/document.xml", doc_xml)
            zf.writestr("word/_rels/document.xml.rels", doc_rels)
            for i, (_, p, _, _) in enumerate(self.images):
                zf.write(p, f"word/media/img_{i + 1}_{p.name}")


# ----------------------------------------------------------------------
# 4. IEEE References (17 Verified Citations)
# ----------------------------------------------------------------------
IEEE_REFERENCES: List[str] = [
    "[1] M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson, and C. E. Leiserson, \"Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics,\" in Proc. KDD Workshop on Anomaly Detection in Finance, 2019, arXiv:1908.02591.",
    "[2] Y. Elmougy and L. Liu, \"Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics,\" in Proc. 29th ACM SIGKDD Conf. Knowl. Discov. Data Min. (KDD '23), Long Beach, CA, USA, Aug. 2023, doi: 10.1145/3580305.3599803.",
    "[3] T. N. Kipf and M. Welling, \"Semi-Supervised Classification with Graph Convolutional Networks,\" in Proc. 5th Int. Conf. Learn. Represent. (ICLR), 2017.",
    "[4] W. L. Hamilton, R. Ying, and J. Leskovec, \"Inductive Representation Learning on Large Graphs,\" in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, pp. 1024–1034, 2017.",
    "[5] P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, \"Graph Attention Networks,\" in Proc. 6th Int. Conf. Learn. Represent. (ICLR), 2018.",
    "[6] M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov, and M. Welling, \"Modeling Relational Data with Graph Convolutional Networks,\" in The Semantic Web (ESWC 2018), LNCS vol. 10843, pp. 593–607, Springer, 2018, doi: 10.1007/978-3-319-93417-4_38.",
    "[7] X. Wang, H. Ji, C. Shi, B. Wang, Y. Ye, P. Cui, and P. S. Yu, \"Heterogeneous Graph Attention Network,\" in Proc. World Wide Web Conf. (WWW '19), pp. 2022–2032, 2019, doi: 10.1145/3308558.3313562.",
    "[8] Z. Hu, Y. Dong, K. Wang, and Y. Sun, \"Heterogeneous Graph Transformer,\" in Proc. Web Conf. (WWW '20), pp. 2704–2710, 2020, doi: 10.1145/3366423.3380027.",
    "[9] A. Pareja, G. Domeniconi, J. Chen, T. Ma, T. Suzumura, H. Kanezashi, T. Kaler, T. B. Schardl, and C. E. Leiserson, \"EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs,\" in Proc. AAAI Conf. Artif. Intell., vol. 34, no. 04, pp. 5363–5370, 2020, doi: 10.1609/aaai.v34i04.5984.",
    "[10] D. Xu, C. Ruan, E. Korpeoglu, S. Kumar, and K. Achan, \"Inductive Representation Learning on Temporal Graphs,\" in Proc. Int. Conf. Learn. Represent. (ICLR), 2020.",
    "[11] Y. Shi, Z. Huang, S. Feng, H. Zhong, W. Wang, and Y. Sun, \"Masked Label Prediction: Unified Message Passing Model for Semi-Supervised Classification,\" in Proc. 30th Int. Joint Conf. Artif. Intell. (IJCAI-21), 2021.",
    "[12] S. M. Kazemi, R. Goel, S. Eghbali, J. Ramanan, J. Sahota, S. Thakur, S. Wu, C. Smyth, P. Poupart, and M. A. Brubaker, \"Time2Vec: Learning a Vector Representation of Time,\" arXiv:1907.05321, Jul. 2019.",
    "[13] T.-Y. Lin, P. Goyal, R. B. Girshick, K. He, and P. Dollár, \"Focal Loss for Dense Object Detection,\" in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), pp. 2980–2988, 2017.",
    "[14] M. Fey and J. E. Lenssen, \"Fast Graph Representation Learning with PyTorch Geometric,\" in ICLR Workshop on Representation Learning on Graphs and Manifolds, 2019, arXiv:1903.02428.",
    "[15] I. Loshchilov and F. Hutter, \"Decoupled Weight Decay Regularization,\" in Proc. 7th Int. Conf. Learn. Represent. (ICLR), 2019.",
    "[16] Z. Lin, Q. Luo, D. Wu, J. Shen, L. Li, X. Nong, and Z. Qin, \"Detecting illicit transactions in bitcoin: a wavelet-temporal graph transformer approach for anti-money laundering,\" Scientific Reports, vol. 16, art. 1548, Jan. 2026, doi: 10.1038/s41598-025-23901-3.",
    "[17] T. Chen and C. Guestrin, \"XGBoost: A Scalable Tree Boosting System,\" in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD '16), pp. 785–794, 2016.",
]


def _load_verified_numbers() -> dict:
    s4_df = pd.read_csv(STAGE4_DIR / "stage4_seed42_comparison.csv")
    with open(ROOT / "results" / "causal_adaptive_hgnn_local_only_h64_l2_focal_a0.75_g2.0_e120_results.json", encoding="utf-8") as f:
        causal_test = json.load(f)
    with open(STAGE4_DIR / "E1_raw_time2vec_2way" / "metrics.json", encoding="utf-8") as f:
        e1_m = json.load(f)
    with open(STAGE4_DIR / "E2_fixed_haar_time2vec_3way" / "metrics.json", encoding="utf-8") as f:
        e2_m = json.load(f)
    with open(STAGE4_DIR / "E3_adaptive_mlp_time2vec_3way" / "metrics.json", encoding="utf-8") as f:
        e3_m = json.load(f)
    with open(STAGE4_DIR / "E4_adaptive_fft_time2vec_3way" / "metrics.json", encoding="utf-8") as f:
        e4_m = json.load(f)

    # Read completed E0 seeds 42, 43, 44; verify status of E1/E2/E4
    e0_runs = []
    for seed in (42, 43, 44):
        p = (
            STAGE4_DIR / "E0_baseline" / "metrics.json"
            if seed == 42
            else MULTISEED_DIR / f"E0_baseline_seed{seed}" / "metrics.json"
        )
        if p.exists():
            with open(p, encoding="utf-8") as f:
                e0_runs.append(json.load(f))

    return {
        "s4_df": s4_df,
        "causal_test": causal_test,
        "mod_weights": {
            "E1": e1_m["modality_weights_val_step39"],
            "E2": e2_m["modality_weights_val_step39"],
            "E3": e3_m["modality_weights_val_step39"],
            "E4": e4_m["modality_weights_val_step39"],
        },
        "e0_multiseed": e0_runs,
    }


def build_report() -> None:
    wc = _assert_word_counts()
    _generate_prototype_sample_figures()
    data = _load_verified_numbers()

    team_headers = ["Sl No", "Name", "Reg. No.", "Signature"]
    team_rows = [
        ["1", "Rowthu Kalyani", "23L31A12F0", ""],
        ["2", "Sakalabattula Srivalli", "23L31A12F3", ""],
        ["3", "Tatori Sarvani", "23L31A12G6", ""],
        ["4", "Senapathi Rahul", "23L31A12F7", ""],
        ["5", "Polisetti Siva Shankar Ajay", "23L31A12D1", ""],
    ]

    # Build DOCX
    doc = SimpleDocxBuilder()
    doc.add_paragraph("VIGNAN'S INSTITUTE OF INFORMATION TECHNOLOGY (AUTONOMOUS)", bold=True, font_size_pt=14, align="center", color_hex="9B1C1C", space_after_pt=2)
    doc.add_paragraph("(Approved by AICTE-New Delhi & Affiliated to JNTU-GV, Vizianagaram) | Beside VSEZ, Duvvada, Vadlapudi Post, Gajuwaka, Visakhapatnam - 530 049", font_size_pt=9, align="center", space_after_pt=8)
    doc.add_paragraph("IV-Year Sec: -C; Batch-8", bold=True, font_size_pt=12, align="center", space_after_pt=6)
    doc.add_table(team_headers, team_rows, font_size_pt=10)
    doc.add_paragraph("Signature:", font_size_pt=11, space_before_pt=6, space_after_pt=2)
    doc.add_paragraph("Project Guide Name: Mrs. Y. Jayalakshmi", bold=True, font_size_pt=11, space_after_pt=12)

    doc.add_paragraph(PROJECT_TITLE, bold=True, font_size_pt=13, align="center", color_hex="1A365D", space_before_pt=4, space_after_pt=10)
    doc.add_label_value_paragraph("Abstract: ", ABSTRACT_TEXT, space_after_pt=6)
    doc.add_label_value_paragraph("Keywords: ", "; ".join(KEYWORDS_LIST), space_after_pt=10)

    # 1. Introduction
    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(INTRO_TEXT)

    # 2. Literature Review
    doc.add_heading("2. Literature Review", level=1)
    doc.add_paragraph(LIT_REVIEW_TEXT)

    # 3. Research Gap
    doc.add_heading("3. Research Gap", level=1)
    doc.add_bullet("Full-Horizon & Descendant Leakage in Standard Elliptic++ Benchmarks: ", "An empirical audit of raw Elliptic++ files revealed that all 55 columns in wallets_features.csv remain invariant across time steps (embedding future block appearances up to Step 49), while precomputed Aggregate_feature_1–72 and out_txs_degree incorporate within-step descendant neighbors. Cumulative multi-step snapshots (G_39, G_49) further expose 31.00% of validation and 33.07% of test transactions to wallets executing later transactions within the same split window.")
    doc.add_bullet("Reproducibility & Temporal Leakage in Recent Wavelet Graph Transformers: ", "ChronoWave-GNN (2026) evaluates a stratified 80/10/10 split that mixes transactions across all 49 time steps, omits exact TransformerConv dimensions and runnable source code, and reports 45,576 labeled nodes (~21.0% illicit) versus the canonical 46,564 labeled nodes (9.76% illicit) in Elliptic++.")
    doc.add_bullet("Loss of Short-Term vs. Long-Term Dynamics Under Causal Constraints: ", "Pure cumulative wallet summaries combined with unweighted SAGEConv neighbor averaging cannot distinguish sudden laundering bursts (lag = 1–2 steps) from stale activity (lag >> 10) unless explicit relative-lag temporal encodings are supplied.")
    doc.add_bullet("Unvalidated Tabular Wavelet Assumptions: ", "Applying fixed 1D Haar wavelets over anonymized, unordered Local_feature_1–93 columns lacks theoretical ordering guarantees and requires controlled ablation against learnable basis-aligned MLP and FFT transforms under strict causal evaluation.")

    # 4. Research Objectives
    doc.add_heading("4. Research Objectives", level=1)
    doc.add_bullet("Objective 1 — Causal Point-in-Time Feature Engineering: ", "Construct strictly causal 27-dimensional wallet behavioral features aggregated exclusively over t_prev < t without reading raw wallet lifetime tables or class labels.")
    doc.add_bullet("Objective 2 — Target-Isolated Pre-Step Graph Protocol: ", "Build per-step heterogeneous graphs G_causal(t) preserving target isolation (target out_degree = 0 across all 6 relations) and verify zero target-to-target and zero future-to-past gradient leakage.")
    doc.add_bullet("Objective 3 — Adaptive Temporal-Frequency HGNN Architecture: ", "Preserve AdaptiveRelationHGNN (E0) as an untouched baseline and develop CausalTempFreqHGNN (E1–E4) integrating causal relative-lag Time2Vec (log1p(t_cur - t_tx)), level-2 Fixed Haar vs. adaptive MLP/FFT feature transforms, and per-node normalized softmax gating.")
    doc.add_bullet("Objective 4 — Controlled Ablation, Deployment & Reporting: ", "Evaluate E0–E4 under identical chronological splits (Train 1–29, Val 30–39), track held-out test behavior (40–49) separately, and deploy a verified local Streamlit AML prototype.")

    # 5. Methodology
    doc.add_heading("5. Methodology", level=1)
    doc.add_heading("5.1 Elliptic++ Dataset & Chronological Split", level=2)
    doc.add_paragraph(
        "The Elliptic++ dataset comprises 203,769 Bitcoin transactions across 49 discrete time steps (4,545 illicit, 42,019 licit, 157,205 unknown) and 822,942 unique wallet addresses (920,691 deduplicated wallet-step observations). Untimed AddrAddr_edgelist.csv edges (2,868,964 raw) are excluded. A strictly disjoint chronological split assigns steps 1–29 to Training (26,381 labeled; 10.88% illicit), steps 30–39 to Validation (8,999 labeled; 11.53% illicit), and steps 40–49 to Testing (11,184 labeled; 5.69% illicit). Transaction features are restricted to Local_feature_1–93 normalized using a median imputer and StandardScaler fitted exclusively on training steps 1–29 (note: Elliptic's raw upstream Local_feature_1–93 carry global standardization from dataset release)."
    )
    doc.add_table(
        ["Split", "Steps", "All Txs", "Known Txs", "Illicit", "Licit", "Illicit %"],
        [
            ["Train", "1–29", "120,804", "26,381", "2,871", "23,510", "10.88%"],
            ["Validation", "30–39", "36,318", "8,999", "1,038", "7,961", "11.53%"],
            ["Test (Held-Out)", "40–49", "46,647", "11,184", "636", "10,548", "5.69%"],
            ["Total", "1–49", "203,769", "46,564", "4,545", "42,019", "9.76%"],
        ],
    )

    doc.add_heading("5.2 Strictly Causal Wallet Features (27 Dimensions)", level=2)
    doc.add_paragraph(
        "Wallet features are reconstructed from AddrTx_edgelist.csv, TxAddr_edgelist.csv, and 9 intrinsic ledger columns of txs_features.csv strictly for t_prev < t: has_prior_history (unscaled 0/1 indicator), transaction/sender/receiver counts, active steps, relative age (t - t_first), recency (t - t_last), active span, total/min/max/mean BTC transacted, sent, and received, fee statistics, sender ratio, mean tx size, and mean I/O address count. Because raw bipartite edges lack per-address UTXO splits, BTC and fee statistics represent transaction-level amounts associated with participating wallets rather than network-conserving balances. StandardScaler is fitted via partial_fit strictly on 7,555,817 observed wallet states from steps 2–29, keeping unseen wallets exact 0.0 vectors."
    )

    doc.add_heading("5.3 Pre-Step Target-Isolated Heterogeneous Graph G_causal(t)", level=2)
    doc.add_paragraph(
        "At prediction step t, G_causal(t) includes historical transactions (time < t) and target transactions (time == t) with compacted active wallets (<= t). Transaction-flow edges (tx_flow, rev_tx_flow) and transaction-to-wallet update edges (outputs_to, rev_inputs_to) are restricted strictly to time < t, whereas wallet-to-transaction edges (inputs_to, rev_outputs_to) span time <= t. Consequently, every target transaction has out-degree = 0 across all 6 relations and cannot influence peer target nodes or update wallet embeddings."
    )
    doc.add_image(REPORT_ASSETS / "system_pipeline_diagram.png", "Figure 1: Strictly causal pre-step pipeline and bipartite heterogeneous relation constraints.", width_inches=6.2)

    doc.add_heading("5.4 Baseline & Proposed CausalTempFreqHGNN Architectures", level=2)
    doc.add_paragraph(
        "Baseline E0 (AdaptiveRelationHGNN, 95,179 params) projects transaction (93->64) and wallet (27->64) inputs via Linear-LayerNorm-ReLU-Dropout(0.3), applies 2 layers of AdaptiveRelationConv (SAGEConv mean aggregators weighted per layer and target node type by softmax relation logits), concatenates [tx_h0 || tx_h2] (128 dims), and predicts logits via a 128->32->1 MLP. Proposed CausalTempFreqHGNN (E1–E4) preserves the 27->64 wallet encoder and AdaptiveRelationConv backbone untouched while augmenting transaction inputs with: (a) Module A feature transforms (E2: orthonormal level-2 Haar 93->95->64; E3: basis-aligned MLP 93->64->64; E4: basis-aligned 1D rfft/irfft with 2 learnable spectral bands—treated strictly as an empirical hypothesis over latent channels rather than physical frequencies); (b) Module B relative-lag encoder computing lag = current_step - t_tx >= 0, log1p(lag), and 8-dim Time2Vec -> 64; and (c) Module C per-node LayerNorm + softmax gating across active branches. All models train with BinaryFocalLossSum(alpha=0.75, gamma=2.0), AdamW(lr=1e-3, wd=1e-4), grad_clip=2.0, max_epochs=120, and patience=20 on Val PR-AUC."
    )
    doc.add_image(REPORT_ASSETS / "model_comparison_diagram.png", "Figure 2: Baseline AdaptiveRelationHGNN (E0) vs. CausalTempFreqHGNN (E1–E4).", width_inches=6.2)

    doc.add_heading("5.5 Causal Isolation & Reproducibility Verification", level=2)
    doc.add_paragraph(
        "Stage 2 multi-step tests across steps [2, 10, 29, 30, 39, 49] empirically confirmed target out-degree = 0, exact 0.0e+00 logit and gate perturbation difference under target peer corruption, exact 0.0e+00 peer and target-to-wallet gradients, label-mutation invariance (0.0e+00), rejection of negative lags (tx_time > current_step), and 0.0e+00 invariance to simulated future perturbations. Under 2 message-passing layers, the four tx_flow.lin_l neighbor weights receive exact 0.0 gradients because historical tx_flow has no 2-hop path to target nodes (confirmed via an in-memory 3-layer probe yielding 7.485e-04 layer-0 gradient). Stage 3 one-epoch dry runs verified bit-exact Seed-42 CPU reproducibility (0.0 max diff across weights, losses, and 8,999 validation probabilities)."
    )

    # 6. Results and Discussions (preserving exact 5 template sub-bullets)
    doc.add_heading("6. Results and Discussions", level=1)

    doc.add_bullet("Application (App): ", "An interactive seven-section Streamlit presentation prototype (prototype/app.py) was developed in Python using the project's hgnn_env environment (Streamlit 1.68.0, Plotly 7.2.0, PyTorch 2.15.0+cpu). A sidebar workflow guides reviewers through Project Overview, System Architecture, Dataset Explorer, Model Architecture, Model Performance, Live Prediction Demo, and Explainability without triggering model retraining at startup.")
    doc.add_bullet("Dashboard: ", "The dashboard renders interactive Plotly charts directly from saved artifacts: Elliptic++ class imbalance and chronological step-shift diagnostics, Stage 4 training/validation convergence curves, per-model confusion matrices, modality gate weight allocations (raw vs. freq vs. time), and a live read-only tracker separating completed Seed-42/E0 multi-seed runs from pending E1/E2/E4 runs.")
    doc.add_bullet("Input: ", "The prototype consumes verified read-only pre-step cached graphs (causal_step_30..39.pt containing 93 normalized Local features, integer time steps, and 27 causal wallet features) plus transaction lookup metadata. Users filter validation steps (30–39) by class or enter a txId directly; Figure 3 illustrates the real input configuration for validation transaction txId 235811788 at Step 30.")
    doc.add_image(REPORT_ASSETS / "prototype_input_preview.png", "Figure 3: Sample Prototype Input Summary for Validation Transaction txId 235811788 (Step 30).", width_inches=5.8)

    doc.add_bullet("Processing: ", "On prediction trigger, prototype/inference.py loads the single selected cached step snapshot and verified Stage 4 checkpoint (best_model.pt) into CPU memory, validates target_known_mask alignment, executes torch.no_grad() forward inference computing raw logit, sigmoid probability, and per-node modality gate weights, retrieves up to 15 incident 1-hop strictly historical wallet records (< t), and immediately releases graph memory via garbage collection. A clearly labelled fallback demo mode triggers if checkpoint files are absent.")
    doc.add_bullet("Output: ", "Table 2 summarizes Stage 4 Seed-42 controlled ablation performance on Validation steps 30–39 (8,999 transactions, 1,038 illicit). All proposed temporal/frequency variants (E1–E4) outperform E0 baseline (PR-AUC 0.9291, F1 0.8862). Causal relative-lag Time2Vec alone (E1, +1,362 params) contributes +0.0084 PR-AUC (0.9375) and +0.0111 F1 (0.8973). Fixed Level-2 Haar + Time2Vec + 3-way Gate (E2) achieves the highest Validation PR-AUC (0.9408), ROC-AUC (0.9814), Recall (0.8661), and F1 (0.9013), maintaining the smoothest validation loss trajectory (Figure 4). Adaptive MLP (E3) exhibits mild validation-loss overfitting after epoch 55 (0.9370 PR-AUC), while Adaptive FFT (E4) converges earliest (Best Epoch 68) with peak precision (0.9607) but slightly lower PR-AUC (0.9389) and higher Peak RAM (3,817.4 MB vs. 3,340.5 MB E0). Figure 5 displays live E2 checkpoint output on txId 235811788 (P(Illicit)=0.9604, True=Illicit, Haar gate weight=0.8070).")

    # Seed-42 Table
    s4_rows = []
    for _, r in data["s4_df"].iterrows():
        s4_rows.append([
            r["Experiment"],
            f"{int(r['Params']):,}",
            f"{int(r['Best_Epoch'])}/{int(r['Epochs_Run'])}",
            f"{r['Threshold']:.2f}",
            f"{r['Val_PR_AUC']:.4f}",
            f"{r['Val_ROC_AUC']:.4f}",
            f"{r['Val_Precision']:.4f}",
            f"{r['Val_Recall']:.4f}",
            f"{r['Val_F1']:.4f}",
            f"{r['Train_Time_s']:.0f}s",
            f"{r['Peak_RAM_MB']:.0f}",
        ])
    doc.add_table(
        ["Exp", "Params", "BestEp", "Thr", "PR-AUC", "ROC-AUC", "Prec", "Rec", "F1", "Train", "PeakMB"],
        s4_rows,
        font_size_pt=8.5,
    )
    doc.add_image(REPORT_ASSETS / "stage4_convergence_curves.png", "Figure 4: Stage 4 Seed-42 training/validation convergence curves (Steps 1–29 / 30–39).", width_inches=6.0)
    doc.add_image(REPORT_ASSETS / "stage4_ablation_metrics_comparison.png", "Figure 5: Stage 4 Seed-42 validation metrics, runtime, and Peak RAM comparison.", width_inches=6.0)
    doc.add_image(REPORT_ASSETS / "prototype_output_preview.png", "Figure 6: Live E2 Checkpoint Prediction Output and Per-Node Gate Weights for txId 235811788.", width_inches=5.8)

    # Multi-seed Table & Held-out Test Caution
    doc.add_paragraph(
        "Multi-Seed & Held-Out Causal Test Analysis: Multi-seed runs (seeds 42, 43, 44) are complete only for Baseline E0 (Val PR-AUC = 0.9317 ± 0.0044, Val ROC-AUC = 0.9766 ± 0.0012, F1 = 0.8900 ± 0.0047; Peak RAM 3,247.7 ± 133.6 MB); E1, E2, and E4 multi-seed runs remain in progress/pending (Table 3) and are not claimed as finished. Separately, held-out causal test evaluation of the original baseline E0 checkpoint across steps 40–49 (11,184 targets, 636 illicit) yielded pooled PR-AUC = 0.5993 and F1 = 0.6752—achieving strong performance on steps 40–42 (PR-AUC = 0.8514, F1 = 0.8352) before collapsing to 0 TP (F1 = 0.0000) across steps 43–49, matching a verified Local_1–93 centroid L2 shift spike to 4.05 and illicit prevalence drop to 0.28%–1.75% (Figure 7). Legacy benchmark runs (e.g., HeteroSAGE full PR-AUC=0.4972 or leaked local_plus_other variants) use non-causal raw wallet features and remain strictly separated.",
        space_after_pt=6,
    )

    e0_vals = data["e0_multiseed"]
    ms_rows = []
    for r in e0_vals:
        ms_rows.append([
            f"E0 (Seed {r['seed']})",
            "Completed",
            f"{r['best_epoch']}/{r['epochs_run']}",
            f"{r['best_val_pr_auc']:.4f}",
            f"{r['val_roc_auc']:.4f}",
            f"{r['val_precision']:.4f}",
            f"{r['val_recall']:.4f}",
            f"{r['val_f1']:.4f}",
            f"{r['peak_memory_mb']:.1f}",
        ])
    if len(e0_vals) == 3:
        import numpy as np
        prs = [x["best_val_pr_auc"] for x in e0_vals]
        rocs = [x["val_roc_auc"] for x in e0_vals]
        precs = [x["val_precision"] for x in e0_vals]
        recs = [x["val_recall"] for x in e0_vals]
        f1s = [x["val_f1"] for x in e0_vals]
        rams = [x["peak_memory_mb"] for x in e0_vals]
        ms_rows.append([
            "E0 Mean ± Std (n=3)",
            "3/3 Complete",
            "—",
            f"{np.mean(prs):.4f}±{np.std(prs, ddof=1):.4f}",
            f"{np.mean(rocs):.4f}±{np.std(rocs, ddof=1):.4f}",
            f"{np.mean(precs):.4f}±{np.std(precs, ddof=1):.4f}",
            f"{np.mean(recs):.4f}±{np.std(recs, ddof=1):.4f}",
            f"{np.mean(f1s):.4f}±{np.std(f1s, ddof=1):.4f}",
            f"{np.mean(rams):.1f}±{np.std(rams, ddof=1):.1f}",
        ])
    ms_rows.extend([
        ["E1 (Seeds 43, 44)", "In Progress / Pending (Seed 42 done)", "—", "Pending", "Pending", "Pending", "Pending", "Pending", "Pending"],
        ["E2 (Seeds 43, 44)", "Pending (Not Started; Seed 42 done)", "—", "Pending", "Pending", "Pending", "Pending", "Pending", "Pending"],
        ["E4 (Seeds 43, 44)", "Pending (Not Started; Seed 42 done)", "—", "Pending", "Pending", "Pending", "Pending", "Pending", "Pending"],
    ])
    doc.add_table(
        ["Config / Seed", "Status", "BestEp", "PR-AUC", "ROC-AUC", "Prec", "Rec", "F1", "PeakMB"],
        ms_rows,
        font_size_pt=8.5,
    )
    doc.add_image(REPORT_ASSETS / "step43_distribution_shift_diagnostics.png", "Figure 7: Empirical Step 43 distribution shift and per-step causal E0 test recall collapse (Steps 40–49).", width_inches=6.0)

    # 7. Conclusions
    doc.add_heading("7. Conclusions", level=1)
    doc.add_paragraph(CONCLUSIONS_TEXT)

    # 8. References
    doc.add_heading("8. References", level=1)
    for ref in IEEE_REFERENCES:
        doc.add_paragraph(ref, font_size_pt=9.5, space_after_pt=4)

    docx_path = REPORT_DIR / "HGNN_Batch8_Project_Report.docx"
    doc.save(docx_path)

    # Also emit synchronized Markdown report for fast text review
    md_lines = [
        "# VIGNAN'S INSTITUTE OF INFORMATION TECHNOLOGY (AUTONOMOUS)",
        "**IV-Year Sec: -C; Batch-8** | **Project Guide:** Mrs. Y. Jayalakshmi",
        "",
        "| Sl No | Name | Reg. No. | Signature |",
        "| :---: | :--- | :--- | :--- |",
    ]
    for row in team_rows:
        md_lines.append(f"| {row[0]} | {row[1]} | {row[2]} | |")
    md_lines.extend([
        "",
        f"## Project Title",
        f"**{PROJECT_TITLE}** *(Word count: {wc['Project Title']})*",
        "",
        f"**Abstract** *(Word count: {wc['Abstract']})*: {ABSTRACT_TEXT}",
        "",
        f"**Keywords** *({wc['Keywords']} terms)*: " + "; ".join(KEYWORDS_LIST),
        "",
        f"## 1. Introduction *(Word count: {wc['1. Introduction']})*",
        INTRO_TEXT,
        "",
        f"## 2. Literature Review *(Word count: {wc['2. Literature Review']})*",
        LIT_REVIEW_TEXT,
        "",
        "## 3. Research Gap",
        "- Full-horizon & descendant leakage in raw Elliptic++ (`wallets_features.csv` 55 invariant columns, `Aggregate_feature_1–72`, `out_txs_degree`, cumulative snapshots `G_39`/`G_49`).",
        "- Non-causal `stratified 80/10/10` evaluation, missing architectural specifications, and dataset count mismatch (`45,576` vs `46,564`) in ChronoWave-GNN (2026).",
        "- Inability of unweighted cumulative wallet aggregates to separate recent bursts from stale history under strict causality.",
        "- Unverified fixed Haar vs. learnable spectral/MLP transformations over anonymized tabular features.",
        "",
        "## 4. Research Objectives",
        "1. Engineer 27 strictly causal wallet features (`t_prev < t`).",
        "2. Enforce pre-step target-isolated heterogeneous graphs (`out_degree = 0`).",
        "3. Extend `AdaptiveRelationHGNN` (`E0`) modularly into `CausalTempFreqHGNN` (`E1–E4`).",
        "4. Conduct controlled ablations (`E0–E4`), empirical leakage proofs, and deploy a Streamlit prototype.",
        "",
        "## 5. Methodology",
        "- Chronological split: Train `1–29` (`26,381`), Val `30–39` (`8,999`), Test `40–49` (`11,184`).",
        "- `Local_feature_1–93` normalized on training steps `1–29`; `27` causal wallet features normalized on `7,555,817` observed states (`2–29`).",
        "- Target-isolated graph `G_causal(t)`, `CausalTempFreqHGNN` (`Module A/B/C` + `AdaptiveRelationConv`), Stage 2 causal isolation (`0.0` diff & peer grad), Stage 3 seed-42 `0.0` parity.",
        "",
        "![System Pipeline](assets/system_pipeline_diagram.png)",
        "![Model Architecture Comparison](assets/model_comparison_diagram.png)",
        "",
        "## 6. Results and Discussions",
        "- **Application (App):** Seven-section Streamlit prototype (`prototype/app.py`) on `hgnn_env`.",
        "- **Dashboard:** Interactive Plotly charts, confusion matrices, convergence curves, and live multi-seed tracker.",
        "- **Input:** Pre-step cached validation snapshots (`causal_step_30..39.pt`) and transaction selection (`assets/prototype_input_preview.png`).",
        "- **Processing:** Read-only `torch.no_grad()` inference with `best_model.pt` checkpoints and 1-hop historical wallet context.",
        "- **Output:** Seed-42 Val (`30–39`) PR-AUC: `E0=0.9291`, `E1=0.9375`, `E2=0.9408`, `E3=0.9370`, `E4=0.9389`; `E0` 3-seed mean `0.9317 ± 0.0044`; `E1/E2/E4` seeds `43–44` pending; `E0` causal test (`40–49`) `PR-AUC=0.5993` with Step 43 shift collapse.",
        "",
        "![Stage 4 Convergence Curves](assets/stage4_convergence_curves.png)",
        "![Stage 4 Metrics Comparison](assets/stage4_ablation_metrics_comparison.png)",
        "![Live Prototype Output](assets/prototype_output_preview.png)",
        "![Step 43 Shift Diagnostics](assets/step43_distribution_shift_diagnostics.png)",
        "",
        f"## 7. Conclusions *(Word count: {wc['7. Conclusions']})*",
        CONCLUSIONS_TEXT,
        "",
        f"## 8. References *({len(IEEE_REFERENCES)} IEEE citations)*",
    ])
    md_lines.extend(IEEE_REFERENCES)
    md_path = REPORT_DIR / "HGNN_Batch8_Project_Report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print("Word-count verification:", wc)
    print("Generated DOCX:", docx_path)
    print("Generated MD:  ", md_path)


if __name__ == "__main__":
    build_report()
