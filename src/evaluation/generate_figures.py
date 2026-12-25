"""Publication-grade figure generator for MK-FedSecure (SVG + Vector PDF + 300 DPI PNG).

Redesigned after pixel-level visual audit:
  - Fixed FancyBboxPatch padding (`pad=0.004`) so boxes never touch or swallow arrows.
  - Explicit zorder ordering so arrowheads are always crisp and unobscured.
  - Zero overlapping labels in architecture diagrams (Fig. 1-7) and scatter plots (Fig. 14).
  - Exact experimental values from results/metrics/ with 3-decimal bar labels (Fig. 16).
  - Exports editable SVG, vector PDF, and 300 DPI PNG for all 18 figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results" / "metrics"
FIGS = ROOT / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Restrained academic palette
NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#B45309"
CRIMSON = "#991B1B"
INDIGO = "#3730A3"
SLATE = "#475569"
LIGHT_BLUE = "#EFF6FF"
LIGHT_TEAL = "#F0FDFA"
LIGHT_AMBER = "#FFFBEB"
LIGHT_RED = "#FEF2F2"
LIGHT_INDIGO = "#EEF2FF"
LIGHT_GRAY = "#F1F5F9"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#334155"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.2,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "svg.fonttype": "none",  # keep text editable in SVG
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS / f"{stem}.svg", format="svg")
    fig.savefig(FIGS / f"{stem}.pdf", format="pdf")
    fig.savefig(FIGS / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, subtitle="", fc=LIGHT_BLUE, ec=NAVY, lw=1.25, ts=8.5, ss=6.9, title_y=0.66, sub_y=0.30, z=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=TEXT_DARK, zorder=z + 1)
        ax.text(x + w / 2, y + h * sub_y, subtitle, ha="center", va="center", fontsize=ss, color=TEXT_MUTED, zorder=z + 1, linespacing=1.28)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=TEXT_DARK, zorder=z + 1)


def draw_arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.35, style="-|>", ls="-", z=5):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
                          color=color, linewidth=lw, linestyle=ls, zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(arr)


def fig01_architecture() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 5.7))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.962, "MK-FedSecure: Six-Layer Privacy-Preserving Architecture", ha="center", fontsize=12.5, fontweight="bold", color=NAVY)

    # Dashed ciphertext boundary with compact pill badge ending well left of x=0.50 arrow
    enc_zone = FancyBboxPatch((0.035, 0.340), 0.93, 0.285,
                              boxstyle="round,pad=0.005,rounding_size=0.018",
                              facecolor="#F0FDFA", edgecolor=TEAL, linewidth=1.4, linestyle="--", zorder=1)
    ax.add_patch(enc_zone)
    ax.text(0.055, 0.625, " CIPHERTEXT BOUNDARY (HEStd_128_classic) ",
            ha="left", va="center", fontsize=6.7, fontweight="bold", color=TEAL, zorder=7,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=TEAL, linewidth=0.9))

    layers = [
        (0.805, 0.105, "Layer 6: Financial Intelligence & Monitoring", "Fraud Risk Scoring  |  PR-AUC / ROC-AUC  |  Institution-Level Alerting", LIGHT_INDIGO, INDIGO),
        (0.665, 0.102, "Layer 5: Adaptive Privacy & Communication Optimisation", "Round-Robin Block Scheduling (50%)  |  Residual Error Feedback  |  Drift-Aware Weighting", LIGHT_AMBER, AMBER),
        (0.495, 0.095, "Layer 4: Privacy-Preserving Federated Aggregation", r"Honest-but-Curious Coordinator: $\mathrm{EvalMult}(p_i) + \mathrm{EvalAdd}$ on Ciphertexts (No Secret Key)", LIGHT_TEAL, TEAL),
        (0.358, 0.095, "Layer 3: Threshold Multiparty CKKS Layer", r"Interactive MultipartyKeyGen ($sk_1, \dots, sk_N$)  |  Joint $pk$  |  DecryptLead / Main / Fusion", LIGHT_TEAL, TEAL),
        (0.205, 0.102, "Layer 2: AR-FIN Local Feature Encoder (Plaintext)", r"Embedding  $\rightarrow$  $2\times$ Residual Blocks  $\rightarrow$  SE Attention  $\rightarrow$  Anomaly Branch  $\rightarrow$  Focal Head (25,731 params)", LIGHT_BLUE, NAVY),
        (0.062, 0.102, "Layer 1: Distributed Financial Data Layer (Local Only)", r"$N = 8$ Institutions  |  180,000 ULB Card Transactions  |  Non-IID Dirichlet $\alpha = 0.5$  |  Raw Data Stays Local", LIGHT_GRAY, SLATE),
    ]
    for y, h, t, s, fc, ec in layers:
        draw_box(ax, 0.075, y, 0.85, h, t, s, fc=fc, ec=ec, lw=1.3, ts=8.9, ss=7.3, title_y=0.65, sub_y=0.30)

    for y1, y2 in [(0.168, 0.201), (0.311, 0.354), (0.457, 0.491), (0.594, 0.661), (0.771, 0.801)]:
        draw_arrow(ax, 0.50, y1, 0.50, y2, color=NAVY, lw=1.45, z=6)

    ax.text(0.50, 0.020, "Solid borders: plaintext local or output domains   |   Dashed boundary: encrypted CKKS polynomial ring domain",
            ha="center", va="center", fontsize=7.6, color=SLATE)
    save_fig(fig, "fig01_architecture")


def fig02_fl_workflow() -> None:
    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.955, "Multi-Institution Federated Learning Workflow (N = 8 Institutions)", ha="center", fontsize=12, fontweight="bold", color=NAVY)

    # Top broadcast feedback line well above all boxes
    bc_y = 0.845
    ax.plot([0.875, 0.875, 0.130], [0.589, bc_y, bc_y], color=INDIGO, lw=1.45, zorder=4)
    draw_arrow(ax, 0.130, bc_y, 0.130, 0.775, color=INDIGO, lw=1.45, z=5)
    ax.text(0.505, bc_y, r"  Global Updated Model:  $w_{\mathrm{global}} \leftarrow w_{\mathrm{global}} + \mathrm{Dec}(ct_{\mathrm{agg}})$  ",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=INDIGO, zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=INDIGO, linewidth=0.9))

    banks = [
        ("Bank 1 (Retail)", r"Local Data + $sk_1$"),
        ("Bank 2 (Boutique)", r"Local Data + $sk_2$"),
        ("Bank 3 (Processor)", r"Local Data + $sk_3$"),
        ("Banks 4–8\n(Consortium)", r"Local Data + $sk_4 \dots sk_8$"),
    ]
    ys = [0.635, 0.455, 0.275, 0.095]
    bh = 0.130
    for (b, sub), y in zip(banks, ys):
        draw_box(ax, 0.035, y, 0.190, bh, b, sub, fc=LIGHT_BLUE, ec=NAVY, ts=8.3, ss=7.0)
        draw_box(ax, 0.275, y + 0.008, 0.160, bh - 0.016, "AR-FIN", "Train locally\n" + r"$\mathrm{Enc}_{pk}(\Delta w_i)$", fc=LIGHT_TEAL, ec=TEAL, ts=8.3, ss=6.8, title_y=0.70, sub_y=0.32)
        draw_arrow(ax, 0.229, y + bh / 2, 0.271, y + bh / 2, color=NAVY, lw=1.3)
        draw_arrow(ax, 0.439, y + bh / 2, 0.516, 0.440 + (y - 0.365) * 0.22, color=TEAL, lw=1.25)

    draw_box(ax, 0.520, 0.285, 0.210, 0.300,
             "Coordinator",
             "Honest-but-Curious\nNo secret key share\n\n" + r"$ct_{\mathrm{agg}} = \bigoplus{}_i\, p_i \odot ct_i$" + "\n(Ciphertext only)",
             fc=LIGHT_AMBER, ec=AMBER, ts=9.2, ss=7.2, title_y=0.78, sub_y=0.38)

    draw_box(ax, 0.785, 0.285, 0.180, 0.300,
             "Threshold\nDecryption",
             "DecryptLead\n+ DecryptMain\n+ Fusion\n" + r"(All $N$ shares)",
             fc=LIGHT_TEAL, ec=TEAL, ts=8.9, ss=7.0, title_y=0.76, sub_y=0.33)

    draw_arrow(ax, 0.734, 0.435, 0.781, 0.435, color=TEAL, lw=1.6)
    ax.text(0.50, 0.032, r"Raw transaction records and secret key shares $sk_i$ never leave their originating institution.", ha="center", fontsize=7.6, color=SLATE)
    save_fig(fig, "fig02_fl_workflow")


def fig03_arfin_encoder() -> None:
    fig, ax = plt.subplots(figsize=(10.0, 3.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.925, "AR-FIN: Adaptive Residual Financial Intelligence Network (25,731 Parameters)", ha="center", fontsize=11.6, fontweight="bold", color=NAVY)

    xs = [0.020, 0.175, 0.340, 0.515, 0.680, 0.840]
    ws = [0.120, 0.130, 0.140, 0.130, 0.125, 0.140]
    items = [
        ("Input\nFeatures", r"$d = 33$" + "\nV1–V28, Time,\nAmt, Cyclical", LIGHT_GRAY, SLATE),
        ("Feature\nEmbedding", r"Linear($33 \rightarrow 64$)" + "\nLayerNorm\nGELU", LIGHT_BLUE, NAVY),
        (r"$2\times$ Residual" + "\nBlocks", r"LN$\rightarrow$Lin$\rightarrow$GELU" + "\nDropout(0.2)\nLinear + Skip", LIGHT_BLUE, NAVY),
        ("Behaviour\nAttention (SE)", r"$64 \rightarrow 16 \rightarrow 64$" + "\nSigmoid Gate\nChannel Weight", LIGHT_AMBER, AMBER),
        ("Anomaly\nBranch", r"AE: $64 \rightarrow 16 \rightarrow 64$" + "\nMSE Score " + r"$e(x)$" + "\nAux Loss: 0.1", LIGHT_TEAL, TEAL),
        ("Classification\nHead", r"Concat $[h, e]$" + "\n" + r"LN$\rightarrow 65 \rightarrow 32 \rightarrow 1$" + "\nFocal Loss " + r"$\gamma = 2$", LIGHT_INDIGO, INDIGO),
    ]
    for x, w, (t, s, fc, ec) in zip(xs, ws, items):
        draw_box(ax, x, 0.255, w, 0.480, t, s, fc=fc, ec=ec, ts=8.3, ss=6.8, title_y=0.72, sub_y=0.31)
    for i in range(len(xs) - 1):
        draw_arrow(ax, xs[i] + ws[i] + 0.004, 0.495, xs[i + 1] - 0.004, 0.495, color=NAVY, lw=1.35)

    # Skip connection over Residual Blocks
    ax.annotate("", xy=(0.465, 0.742), xytext=(0.355, 0.742),
                arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.25, connectionstyle="arc3,rad=-0.28"), zorder=6)
    ax.text(0.410, 0.835, "identity skip", ha="center", fontsize=7.0, color=CRIMSON, fontweight="bold")

    # Main path bypass arrow around Anomaly Branch
    ax.plot([0.649, 0.649, 0.836], [0.255, 0.185, 0.185], color=SLATE, lw=1.1, ls="--", zorder=4)
    draw_arrow(ax, 0.836, 0.185, 0.836, 0.255, color=SLATE, lw=1.1, ls="--", z=5)
    ax.text(0.742, 0.150, "latent vector h", ha="center", fontsize=6.9, color=SLATE)

    ax.text(0.50, 0.065, r"Compact 25,731-parameter footprint packs into 4 CKKS ciphertexts (8,192 slots each) at $N_{\mathrm{poly}} = 16{,}384$.",
            ha="center", fontsize=7.9, color=SLATE)
    save_fig(fig, "fig03_arfin_encoder")


def fig04_mkhe_workflow() -> None:
    fig, ax = plt.subplots(figsize=(9.8, 4.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.915, "Threshold Multiparty CKKS Protocol Workflow (OpenFHE)", ha="center", fontsize=11.6, fontweight="bold", color=NAVY)
    xs = [0.025, 0.220, 0.415, 0.610, 0.805]
    w = 0.165
    steps = [
        ("1. CRS &\nContext", r"$N_{\mathrm{poly}} = 16{,}384$" + "\nscale = 50 bits\ndepth = 1\nHEStd_128_classic", LIGHT_GRAY, SLATE),
        ("2. Multiparty\nKeyGen", r"Chain $sk_1, \dots, sk_N$" + "\nNo trusted dealer\n" + r"Joint $pk = \sum{}_i\, pk_i$", LIGHT_BLUE, NAVY),
        ("3. Local Pack\n& Encrypt", r"Pack $\Delta w_i$ into" + "\n" + r"$4 \times 8{,}192$ slots" + "\n" + r"$ct_i = \mathrm{Enc}_{pk}(\Delta w_i)$", LIGHT_TEAL, TEAL),
        ("4. Homomorphic\nAggregation", r"$ct_{\mathrm{agg}} =$" + "\n" + r"$\bigoplus{}_i\, p_i \odot ct_i$" + "\n(Coordinator)", LIGHT_AMBER, AMBER),
        ("5. Threshold\nDecryption", "Lead + Main shares\n(noise flooding)\nDecryptFusion()", LIGHT_INDIGO, INDIGO),
    ]
    for x, (t, s, fc, ec) in zip(xs, steps):
        draw_box(ax, x, 0.245, w, 0.500, t, s, fc=fc, ec=ec, ts=8.4, ss=6.9, title_y=0.72, sub_y=0.32)
    for i in range(4):
        draw_arrow(ax, xs[i] + w + 0.004, 0.495, xs[i + 1] - 0.004, 0.495, color=NAVY, lw=1.4)
    ax.text(0.50, 0.085, "Threshold Multiparty RLWE (Mouchet et al., 2021) — distinct from dynamic-key CDKS multi-key ciphertext evaluation.",
            ha="center", fontsize=7.6, color=SLATE)
    save_fig(fig, "fig04_mkhe_workflow")


def fig05_key_ciphertext() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.935, "Cryptographic Key-Share Isolation and Decryption Authority", ha="center", fontsize=11.6, fontweight="bold", color=NAVY)

    # Left red dashed boundary for local secret shares
    sk_zone = FancyBboxPatch((0.025, 0.155), 0.230, 0.700,
                             boxstyle="round,pad=0.005,rounding_size=0.018",
                             facecolor="#FFF5F5", edgecolor=CRIMSON, linewidth=1.2, linestyle="--", zorder=1)
    ax.add_patch(sk_zone)
    ax.text(0.140, 0.830, "SECRET KEY DOMAIN", ha="center", fontsize=6.9, fontweight="bold", color=CRIMSON, zorder=2)

    ys = [0.625, 0.410, 0.195]
    labels = [("Institution 1", r"Share $sk_1$ (local)"), ("Institution 2", r"Share $sk_2$ (local)"), (r"Institution $N$", r"Share $sk_N$ (local)")]
    d_labels = [r"Partial Dec $d_1$", r"Partial Dec $d_2$", r"Partial Dec $d_N$"]
    for i, ((inst, sksub), dlab, y) in enumerate(zip(labels, d_labels, ys)):
        draw_box(ax, 0.045, y, 0.190, 0.155, inst, sksub, fc=LIGHT_RED, ec=CRIMSON, ts=8.3, ss=6.9, title_y=0.66, sub_y=0.31)
        draw_box(ax, 0.585, y, 0.195, 0.155, dlab, "Smudging noise\nadded locally", fc=LIGHT_TEAL, ec=TEAL, ts=8.2, ss=6.7, title_y=0.68, sub_y=0.30)
        draw_arrow(ax, 0.239, y + 0.077, 0.336, 0.490, color=CRIMSON, lw=1.15, ls="--", z=5)
        draw_arrow(ax, 0.514, 0.490, 0.581, y + 0.077, color=TEAL, lw=1.25, z=5)
        draw_arrow(ax, 0.784, y + 0.077, 0.836, 0.490, color=INDIGO, lw=1.25, z=5)

    draw_box(ax, 0.340, 0.345, 0.170, 0.290, r"Joint $pk$ &" + "\n" + r"$ct_{\mathrm{agg}}$", "Public info\n512.8 KB\nper chunk", fc=LIGHT_AMBER, ec=AMBER, ts=8.5, ss=7.0, title_y=0.72, sub_y=0.32)
    draw_box(ax, 0.840, 0.345, 0.135, 0.290, "Fusion", "Recovers\n" + r"$\sum{}_i\, p_i \Delta w_i$" + "\nonly", fc=LIGHT_INDIGO, ec=INDIGO, ts=8.8, ss=7.0, title_y=0.72, sub_y=0.32)

    ax.text(0.50, 0.065, r"No single key share can decrypt $ct_{\mathrm{agg}}$: unauthorized single-share decryption yields error $\approx 10^{30}$ in OpenFHE tests.",
            ha="center", fontsize=7.9, color=CRIMSON, fontweight="bold")
    save_fig(fig, "fig05_key_ciphertext")


def fig06_encrypted_aggregation() -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.925, "Adaptive Block-Scheduled Encrypted Aggregation (MK-FedSecure)", ha="center", fontsize=11.6, fontweight="bold", color=NAVY)
    block_y = [0.645, 0.485, 0.320, 0.160]
    active = [True, True, False, False]
    for i, (y, act) in enumerate(zip(block_y, active)):
        fc = LIGHT_TEAL if act else LIGHT_GRAY
        ec = TEAL if act else "#94A3B8"
        st = "ACTIVE  →  Encrypt & Send" if act else "DEFERRED  →  Residual Buffer"
        draw_box(ax, 0.045, y, 0.310, 0.112, f"Block {i+1} (≤ 8,192 params)", st, fc=fc, ec=ec, ts=8.2, ss=6.8, title_y=0.66, sub_y=0.29)
        if act:
            draw_arrow(ax, 0.359, y + 0.056, 0.446, 0.590, color=TEAL, lw=1.35)
        else:
            draw_arrow(ax, 0.359, y + 0.056, 0.446, 0.270, color=SLATE, lw=1.15, ls="--")

    draw_box(ax, 0.450, 0.460, 0.250, 0.270, "Encrypted Round", "2 of 4 active blocks\n50% fewer ciphertexts\nEvalMult + EvalAdd", fc=LIGHT_AMBER, ec=AMBER, ts=8.7, ss=7.0, title_y=0.72, sub_y=0.33)
    draw_box(ax, 0.450, 0.155, 0.250, 0.230, "Error Feedback", r"$r_i \leftarrow$ deferred $\Delta w_i$" + "\nRe-injected in next\nscheduled round", fc=LIGHT_BLUE, ec=NAVY, ts=8.6, ss=6.9, title_y=0.72, sub_y=0.32)
    draw_box(ax, 0.770, 0.325, 0.185, 0.365, "Global\nUpdate", "Threshold\nDecrypt +\nFusion\n(All shares)", fc=LIGHT_INDIGO, ec=INDIGO, ts=8.9, ss=7.0, title_y=0.73, sub_y=0.32)
    draw_arrow(ax, 0.704, 0.595, 0.766, 0.525, color=INDIGO, lw=1.5)
    ax.text(0.50, 0.055, "Data-independent round-robin scheduling lowers upload volume and HE latency by ~40% without leaking gradient locations.",
            ha="center", fontsize=7.6, color=SLATE)
    save_fig(fig, "fig06_encrypted_aggregation")


def fig07_end_to_end_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(9.8, 3.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.905, "End-to-End Experimental & Validation Pipeline", ha="center", fontsize=11.6, fontweight="bold", color=NAVY)
    xs = [0.020, 0.185, 0.350, 0.515, 0.680, 0.845]
    w = 0.130
    items = [
        ("Raw Data", "ULB Credit Card\n284,807 tx", LIGHT_GRAY, SLATE),
        ("Clean & Split", "180,000 unique\nTemporal 70/15/15", LIGHT_BLUE, NAVY),
        ("FL Partition", "N = 8 Banks\nIID & Dir. α=0.5/0.2", LIGHT_BLUE, NAVY),
        ("Local + HE", "AR-FIN Training\nOpenFHE tCKKS", LIGHT_TEAL, TEAL),
        ("Evaluation", "PR/ROC-AUC, F1\nMIA & Crypto Err", LIGHT_AMBER, AMBER),
        ("Validation", "Bootstrap CIs\nWilcoxon/Friedman", LIGHT_INDIGO, INDIGO),
    ]
    for x, (t, s, fc, ec) in zip(xs, items):
        draw_box(ax, x, 0.220, w, 0.500, t, s, fc=fc, ec=ec, ts=8.3, ss=6.7, title_y=0.69, sub_y=0.31)
    for i in range(5):
        draw_arrow(ax, xs[i] + w + 0.004, 0.470, xs[i + 1] - 0.004, 0.470, color=NAVY, lw=1.35)
    save_fig(fig, "fig07_end_to_end_pipeline")


def fig08_convergence(fl_hist: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.35))
    palette = {
        "FedAvg": SLATE, "FedProx": "#0284C7", "SCAFFOLD": "#6D28D9",
        "SecAgg": "#64748B", "SingleKey-CKKS": AMBER,
        "Threshold-MK-CKKS": TEAL, "MK-FedSecure": CRIMSON,
    }
    handles, labels = [], []
    for label, h in fl_hist.items():
        lw = 2.4 if label == "MK-FedSecure" else 1.35
        ls = "-" if label in ("MK-FedSecure", "Threshold-MK-CKKS", "FedAvg") else "--"
        ln, = axes[0].plot(h["round"], h["val_pr_auc"], label=label, color=palette.get(label, NAVY), linewidth=lw, linestyle=ls)
        axes[1].plot(h["round"], h["val_f1"], label=label, color=palette.get(label, NAVY), linewidth=lw, linestyle=ls)
        handles.append(ln); labels.append(label)
    axes[0].set_title("Validation PR-AUC Convergence"); axes[0].set_xlabel("Communication Round"); axes[0].set_ylabel("PR-AUC"); axes[0].grid(True)
    axes[1].set_title("Validation Fraud-Class F1 Convergence"); axes[1].set_xlabel("Communication Round"); axes[1].set_ylabel("Fraud F1-Score"); axes[1].grid(True)
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.0, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    save_fig(fig, "fig08_convergence")


def fig09_roc_curves(preds) -> None:
    y = preds["y_test"]
    fig, ax = plt.subplots(figsize=(6.4, 4.9))
    series = [
        ("Centralised AR-FIN", "cent_Centralised_AR-FIN", NAVY, "-"),
        ("XGBoost (Cent.)", "cent_XGBoost", "#0284C7", ":"),
        ("FedAvg", "fl_FedAvg", SLATE, "--"),
        ("FedProx", "fl_FedProx", AMBER, "--"),
        ("Threshold-MK-CKKS", "fl_Threshold-MK-CKKS", TEAL, "-."),
        ("MK-FedSecure (Ours)", "fl_MK-FedSecure", CRIMSON, "-"),
    ]
    for lab, key, col, ls in series:
        if key not in preds: continue
        fpr, tpr, _ = roc_curve(y, preds[key])
        auc = np.trapezoid(tpr, fpr)
        ax.plot(fpr, tpr, label=f"{lab} (AUC={auc:.3f})", color=col, linestyle=ls, linewidth=2.2 if "Ours" in lab else 1.5)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5, label="Random")
    ax.set_title("ROC Curves on Held-Out Future Test Set (n = 27,001)")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.grid(True); ax.legend(loc="lower right", fontsize=8.3)
    save_fig(fig, "fig09_roc_curves")


def fig10_pr_curves(preds) -> None:
    y = preds["y_test"]
    fig, ax = plt.subplots(figsize=(6.4, 4.9))
    series = [
        ("Centralised AR-FIN", "cent_Centralised_AR-FIN", NAVY, "-"),
        ("XGBoost (Cent.)", "cent_XGBoost", "#0284C7", ":"),
        ("FedAvg", "fl_FedAvg", SLATE, "--"),
        ("FedProx", "fl_FedProx", AMBER, "--"),
        ("Threshold-MK-CKKS", "fl_Threshold-MK-CKKS", TEAL, "-."),
        ("MK-FedSecure (Ours)", "fl_MK-FedSecure", CRIMSON, "-"),
    ]
    for lab, key, col, ls in series:
        if key not in preds: continue
        prec, rec, _ = precision_recall_curve(y, preds[key])
        ap = average_precision_score(y, preds[key])
        ax.plot(rec, prec, label=f"{lab} (AP={ap:.3f})", color=col, linestyle=ls, linewidth=2.2 if "Ours" in lab else 1.5)
    ax.axhline(y.mean(), color="k", linestyle=":", linewidth=0.9, alpha=0.6, label=f"Prevalence ({y.mean()*100:.2f}%)")
    ax.set_title("Precision-Recall Curves on Held-Out Future Test Set")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.03); ax.grid(True); ax.legend(loc="lower left", fontsize=8.2)
    save_fig(fig, "fig10_pr_curves")


def fig11_confusion_matrix(fl_res: dict) -> None:
    r = fl_res["MK-FedSecure"][0]
    cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    fig, ax = plt.subplots(figsize=(5.1, 4.3))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            col = "white" if val > cm.max() * 0.5 else TEXT_DARK
            ax.text(j, i, f"{val:,}", ha="center", va="center", fontsize=13, fontweight="bold", color=col)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted: Legit", "Predicted: Fraud"]); ax.set_yticklabels(["Actual: Legit", "Actual: Fraud"])
    ax.set_title(f"MK-FedSecure Confusion Matrix (Seed 42)\nF1={r['fraud_f1']:.3f}, Recall={r['recall']:.3f}, FPR={r['fpr']*100:.3f}%")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, "fig11_confusion_matrix")


def fig12_he_latency(crypto: dict) -> None:
    row8 = [x for x in crypto["client_scalability"] if x["n_clients"] == 8][0]
    s, m, a = row8["single"], row8["multiparty"], row8["secagg"]
    labels = ["SecAgg\n(Masking)", "SingleKey-CKKS\n(OpenFHE)", "Threshold-MK-CKKS\n(OpenFHE, N=8)"]
    enc = [a["mask_ms"], s["total_enc_ms"], m["total_enc_ms"]]
    ev = [a["eval_ms"], s["eval_ms"], m["eval_ms"]]
    dec = [0.0, s["total_dec_ms"], m["total_dec_ms"] + m["fusion_ms"]]

    fig, ax = plt.subplots(figsize=(7.3, 4.3))
    x = np.arange(len(labels))
    ax.bar(x, enc, width=0.50, label="Encrypt / Mask", color=NAVY)
    ax.bar(x, ev, width=0.50, bottom=enc, label="Homomorphic Eval / Sum", color=AMBER)
    ax.bar(x, dec, width=0.50, bottom=np.array(enc) + np.array(ev), label="Decrypt + Fusion", color=TEAL)
    totals = np.array(enc) + np.array(ev) + np.array(dec)
    for i, t in enumerate(totals):
        ax.text(i, t + 4.5, f"{t:.1f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold", color=TEXT_DARK)
    ax.set_ylim(0, max(totals) * 1.18)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Round Latency (ms) — 25,731 Parameters")
    ax.set_title("Cryptographic Aggregation Latency Breakdown (HEStd_128_classic)")
    ax.grid(axis="y"); ax.legend(fontsize=8.5, loc="upper left")
    save_fig(fig, "fig12_he_latency")


def fig13_comm_overhead(fl_res: dict) -> None:
    labels = list(fl_res.keys())
    comms = [np.mean([r["total_comm_mb"] for r in fl_res[k]]) for k in labels]
    colors = [CRIMSON if k == "MK-FedSecure" else (TEAL if "CKKS" in k else SLATE) for k in labels]
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(len(labels))
    bars = ax.bar(x, comms, color=colors, width=0.58)
    for b, v in zip(bars, comms):
        ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, max(comms) * 1.16)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=16, ha="right")
    ax.set_ylabel("Total Upload Volume (MB, 15 Rounds)")
    ax.set_title("Total Client-to-Coordinator Upload Communication")
    ax.grid(axis="y")
    save_fig(fig, "fig13_comm_overhead")


def fig14_accuracy_vs_he_cost(fl_res: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    # Explicit collision-free label offsets (dx, dy in points) + ha
    offsets = {
        "FedProx":           (10,  -4, "left"),
        "FedAvg":            (10, -14, "left"),
        "SecAgg":            (12,   9, "left"),
        "SCAFFOLD":          (10,  -2, "left"),
        "MK-FedSecure":      ( 0, -24, "center"),
        "SingleKey-CKKS":    (-12, 10, "right"),
        "Threshold-MK-CKKS": (-12,-18, "right"),
    }
    for k, runs in fl_res.items():
        pr = np.mean([r["pr_auc"] for r in runs])
        comm = np.mean([r["total_comm_mb"] for r in runs])
        he_s = np.mean([r["total_he_sec"] for r in runs])
        col = CRIMSON if k == "MK-FedSecure" else (TEAL if "MK-CKKS" in k else (AMBER if "Single" in k else NAVY))
        sz = 170 if k == "MK-FedSecure" else 105
        ax.scatter(comm, pr, s=sz, color=col, edgecolor="white", linewidth=1.3, zorder=5)
        dx, dy, ha = offsets.get(k, (8, 4, "left"))
        ax.annotate(
            f"{k}\n(HE: {he_s:.2f} s)",
            xy=(comm, pr), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=7.6, color=TEXT_DARK,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
        )
    ax.set_xlim(0, 268)
    ax.set_ylim(0.7855, 0.8205)
    ax.set_xlabel("Total Upload Communication (MB, 15 Rounds)")
    ax.set_ylabel("Test PR-AUC (Mean across 3 Seeds)")
    ax.set_title("Predictive Performance vs. Communication & Encryption Cost")
    ax.grid(True)
    save_fig(fig, "fig14_accuracy_vs_he_cost")


def fig15_iid_vs_noniid(het: dict) -> None:
    regimes = ["IID", "NonIID_a0.5", "Severe_a0.2"]
    disp = ["IID", "Non-IID (α = 0.5)", "Severe Non-IID (α = 0.2)"]
    methods = ["FedAvg", "FedProx", "MK-FedSecure"]
    cols = [SLATE, AMBER, CRIMSON]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(len(regimes)); w = 0.25
    for i, (m, c) in enumerate(zip(methods, cols)):
        vals = [het["heterogeneity"][r][m]["pr_auc"] for r in regimes]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, label=m, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(x); ax.set_xticklabels(disp)
    ax.set_ylabel("Test PR-AUC"); ax.set_ylim(0, 0.96)
    ax.set_title("Robustness Across Institutional Data Heterogeneity Regimes")
    ax.grid(axis="y"); ax.legend(fontsize=8.5, loc="upper right")
    save_fig(fig, "fig15_iid_vs_noniid")


def fig16_ablation(abl: dict) -> None:
    short = ["A. Full\nMK-FedSec", "B. No Block\nSched.", "C. No Adapt.\nWeights", "D. No Prox.\nTerm",
             "E. No Resid.\nBlocks", "F. No SE\nAttn.", "G. No Anom.\nBranch", "H. With DP\n(σ=0.02)"]
    pr = [abl[k]["pr_auc"] for k in abl.keys()]
    f1 = [abl[k]["fraud_f1"] for k in abl.keys()]
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    x = np.arange(len(short)); w = 0.37
    ax.bar(x - w / 2, pr, width=w, label="Test PR-AUC", color=NAVY)
    ax.bar(x + w / 2, f1, width=w, label="Fraud F1-Score", color=TEAL)
    for i, (vp, vf) in enumerate(zip(pr, f1)):
        ax.text(i - w / 2, vp + 0.012, f"{vp:.3f}", ha="center", fontsize=6.6, rotation=0)
        ax.text(i + w / 2, vf + 0.012, f"{vf:.3f}", ha="center", fontsize=6.6, rotation=0)
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=7.9)
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.04)
    ax.set_title("Ablation Study of MK-FedSecure Architectural & Cryptographic Components")
    ax.grid(axis="y"); ax.legend(fontsize=8.5, loc="upper right", ncol=2)
    save_fig(fig, "fig16_ablation")


def fig17_mia_evaluation(priv: dict) -> None:
    mia = priv["mia"]
    labels = list(mia.keys())
    aucs = [mia[k]["mia_auc"] for k in labels]
    advs = [mia[k]["mia_adv"] for k in labels]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1))
    x = np.arange(len(labels))
    cols = [NAVY, SLATE, CRIMSON, TEAL, AMBER][:len(labels)]
    axes[0].bar(x, aucs, color=cols, width=0.56)
    axes[0].axhline(0.5, color="k", linestyle="--", linewidth=1.0, label="Random Baseline (0.5)")
    axes[0].set_ylim(0.30, 0.85); axes[0].set_xticks(x)
    axes[0].set_xticklabels([l.replace("_", "\n") for l in labels], fontsize=7.5)
    axes[0].set_ylabel("MIA Attack ROC-AUC"); axes[0].set_title("Membership Inference AUC"); axes[0].grid(axis="y"); axes[0].legend(fontsize=8, loc="upper left")

    axes[1].bar(x, advs, color=cols, width=0.56)
    axes[1].set_ylim(0, 0.62); axes[1].set_xticks(x)
    axes[1].set_xticklabels([l.replace("_", "\n") for l in labels], fontsize=7.5)
    axes[1].set_ylabel(r"Attack Advantage  $2\,|\mathrm{AUC} - 0.5|$"); axes[1].set_title("Membership Inference Advantage"); axes[1].grid(axis="y")
    fig.tight_layout()
    save_fig(fig, "fig17_mia_evaluation")


def fig18_client_scalability(crypto: dict) -> None:
    rows = crypto["client_scalability"]
    ns = [r["n_clients"] for r in rows]
    mk_ms = [r["multiparty"]["total_round_ms"] for r in rows]
    sg_ms = [r["single"]["total_round_ms"] for r in rows]
    sa_ms = [r["secagg"]["total_round_ms"] for r in rows]
    mk_mb = [r["multiparty"]["total_ct_bytes_sent"] / (1024 * 1024) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1))
    axes[0].plot(ns, mk_ms, "o-", color=CRIMSON, linewidth=2.0, label="Threshold-MK-CKKS")
    axes[0].plot(ns, sg_ms, "s--", color=TEAL, linewidth=1.7, label="SingleKey-CKKS")
    axes[0].plot(ns, sa_ms, "^:", color=SLATE, linewidth=1.6, label="SecAgg Masking")
    axes[0].set_xlabel("Number of Participating Institutions (N)")
    axes[0].set_ylabel("Aggregation Round Latency (ms)")
    axes[0].set_title("Cryptographic Round Latency Scaling")
    axes[0].grid(True); axes[0].legend(fontsize=8.3)

    axes[1].plot(ns, mk_mb, "o-", color=NAVY, linewidth=2.0, label="Threshold-MK-CKKS Upload")
    axes[1].set_xlabel("Number of Participating Institutions (N)")
    axes[1].set_ylabel("Per-Round Ciphertext Upload (MB)")
    axes[1].set_title("Linear Ciphertext Communication Scaling (Full Model)")
    axes[1].grid(True); axes[1].legend(fontsize=8.3)
    fig.tight_layout()
    save_fig(fig, "fig18_client_scalability")


def main() -> None:
    fig01_architecture()
    fig02_fl_workflow()
    fig03_arfin_encoder()
    fig04_mkhe_workflow()
    fig05_key_ciphertext()
    fig06_encrypted_aggregation()
    fig07_end_to_end_pipeline()

    with open(METRICS / "federated_results.json") as f: fl_res = json.load(f)
    with open(METRICS / "federated_histories.json") as f: fl_hist = json.load(f)
    with open(METRICS / "heterogeneity_dropout.json") as f: het = json.load(f)
    with open(METRICS / "crypto_benchmarks.json") as f: crypto = json.load(f)
    with open(METRICS / "privacy_attacks.json") as f: priv = json.load(f)
    with open(METRICS / "ablation_results.json") as f: abl = json.load(f)
    preds = np.load(METRICS / "test_predictions.npz")

    fig08_convergence(fl_hist)
    fig09_roc_curves(preds)
    fig10_pr_curves(preds)
    fig11_confusion_matrix(fl_res)
    fig12_he_latency(crypto)
    fig13_comm_overhead(fl_res)
    fig14_accuracy_vs_he_cost(fl_res)
    fig15_iid_vs_noniid(het)
    fig16_ablation(abl)
    fig17_mia_evaluation(priv)
    fig18_client_scalability(crypto)

    print(f"Regenerated all 18 figures (SVG + PDF + 300 DPI PNG) in {FIGS}")


if __name__ == "__main__":
    main()
