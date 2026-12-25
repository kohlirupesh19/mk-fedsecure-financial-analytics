"""Generate all 18 research-grade publication figures (vector PDF + 300 DPI PNG).

Every data figure plots ACTUAL experimental logs from results/metrics/.
Every architecture diagram accurately distinguishes plaintext, ciphertext,
key-share separation, and threshold decryption authority.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results" / "metrics"
FIGS = ROOT / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Consistent publication style
NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
INDIGO = "#4338CA"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
LIGHT_BLUE = "#E0F2FE"
LIGHT_TEAL = "#CCFBF1"
LIGHT_AMBER = "#FEF3C7"
LIGHT_RED = "#FEE2E2"
LIGHT_GRAY = "#E2E8F0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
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
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS / f"{stem}.pdf", format="pdf")
    fig.savefig(FIGS / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, subtitle="", fc=LIGHT_BLUE, ec=NAVY, lw=1.3, ts=8.8, ss=7.2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=ts, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=ss, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts, fontweight="bold", color="#0F172A")


def draw_arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.3, style="-|>", ls="-"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=color, linewidth=lw, linestyle=ls)
    ax.add_patch(arr)


def fig01_architecture() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.96, "MK-FedSecure: Six-Layer Privacy-Preserving Architecture", ha="center", fontsize=12.5, fontweight="bold", color=NAVY)

    # Encryption boundary band
    enc_zone = FancyBboxPatch((0.03, 0.34), 0.94, 0.29, boxstyle="round,pad=0.01,rounding_size=0.02",
                              facecolor="#F0FDFA", edgecolor=TEAL, linewidth=1.4, linestyle="--")
    ax.add_patch(enc_zone)
    ax.text(0.045, 0.605, "CIPHERTEXT BOUNDARY  (HEStd_128_classic  |  OpenFHE Threshold Multiparty CKKS)", fontsize=7.6, fontweight="bold", color=TEAL)

    layers = [
        (0.79, 0.11, "Layer 6: Financial Intelligence & Monitoring", "Fraud Risk Scoring  |  PR-AUC / ROC-AUC  |  Institution-Level Alerting", "#EDE9FE", INDIGO),
        (0.65, 0.11, "Layer 5: Adaptive Privacy & Communication Optimisation", "Block-Scheduled Active Packing (50%)  |  Residual Error Feedback  |  Drift-Aware Weighting", LIGHT_AMBER, AMBER),
        (0.50, 0.09, "Layer 4: Privacy-Preserving Federated Aggregation", "Honest-but-Curious Coordinator: EvalMult(pt_w) + EvalAdd on Ciphertexts (No Secret Key)", LIGHT_TEAL, TEAL),
        (0.36, 0.10, "Layer 3: Threshold Multiparty CKKS Layer", "Interactive MultipartyKeyGen (sk_1..sk_N)  |  Joint pk  |  DecryptLead / Main / Fusion", LIGHT_TEAL, TEAL),
        (0.20, 0.11, "Layer 2: AR-FIN Local Feature Encoder (Plaintext)", "Embedding → 2× Residual Blocks → SE Attention → Anomaly Branch → Focal Head (25,731 params)", LIGHT_BLUE, NAVY),
        (0.05, 0.11, "Layer 1: Distributed Financial Data Layer (Local Only)", "N=8 Banks  |  180,000 ULB Card Transactions  |  Non-IID Dirichlet α=0.5  |  Raw Data Never Leaves", LIGHT_GRAY, SLATE),
    ]
    for y, h, t, s, fc, ec in layers:
        draw_box(ax, 0.07, y, 0.86, h, t, s, fc=fc, ec=ec, lw=1.35)
    for y1, y2 in [(0.16, 0.20), (0.31, 0.36), (0.46, 0.50), (0.59, 0.65), (0.76, 0.79)]:
        draw_arrow(ax, 0.50, y1, 0.50, y2, color=NAVY, lw=1.4)
    ax.text(0.50, 0.015, "Solid boxes: Plaintext local or output domain   |   Dashed region: Encrypted CKKS polynomial ring domain", ha="center", fontsize=7.5, color=SLATE)
    save_fig(fig, "fig01_architecture")


def fig02_fl_workflow() -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.94, "Multi-Institution Federated Learning Workflow (N=8 Banks)", ha="center", fontsize=12, fontweight="bold", color=NAVY)

    # Banks on left
    banks = ["Bank 1\n(Retail)", "Bank 2\n(Boutique)", "Bank 3\n(Processor)", "Bank 4–8\n(Consortium)"]
    ys = [0.70, 0.51, 0.32, 0.12]
    for i, (b, y) in enumerate(zip(banks, ys)):
        draw_box(ax, 0.04, y, 0.18, 0.14, b, f"Local Data + sk_{i+1 if i<3 else '4..8'}", fc=LIGHT_BLUE, ec=NAVY, ts=8.5, ss=7.0)
        draw_box(ax, 0.26, y + 0.015, 0.14, 0.11, "AR-FIN", "Train + Enc_pk(Δw)", fc=LIGHT_TEAL, ec=TEAL, ts=8.2, ss=6.6)
        draw_arrow(ax, 0.22, y + 0.07, 0.26, y + 0.07, color=NAVY)
        draw_arrow(ax, 0.40, y + 0.07, 0.53, 0.50, color=TEAL, lw=1.2)

    # Coordinator in center-right
    draw_box(ax, 0.53, 0.36, 0.21, 0.28, "Coordinator", "Honest-but-Curious\nNo Secret Key Share\n\nΣ EvalMult(ct_i, w_i)\nCiphertext Only", fc=LIGHT_AMBER, ec=AMBER, ts=9.2, ss=7.1)
    # Threshold decryption box
    draw_box(ax, 0.79, 0.36, 0.17, 0.28, "Threshold\nDecryption", "DecryptLead\n+ DecryptMain\n+ Fusion\n(All N shares)", fc=LIGHT_TEAL, ec=TEAL, ts=8.8, ss=6.9)
    draw_arrow(ax, 0.74, 0.50, 0.79, 0.50, color=TEAL, lw=1.5)
    # Broadcast back
    ax.annotate("", xy=(0.13, 0.855), xytext=(0.875, 0.65),
                arrowprops=dict(arrowstyle="-|>", color=INDIGO, lw=1.4, connectionstyle="arc3,rad=0.12"))
    ax.text(0.52, 0.825, "Global Updated Model  w_global ← w_global + Dec(ct_agg)", ha="center", fontsize=8.0, fontweight="bold", color=INDIGO)
    save_fig(fig, "fig02_fl_workflow")


def fig03_arfin_encoder() -> None:
    fig, ax = plt.subplots(figsize=(9.8, 3.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.92, "AR-FIN: Adaptive Residual Financial Intelligence Network (25,731 Parameters)", ha="center", fontsize=11.5, fontweight="bold", color=NAVY)

    xs = [0.02, 0.16, 0.32, 0.49, 0.66, 0.83]
    ws = [0.11, 0.13, 0.14, 0.14, 0.14, 0.15]
    items = [
        ("Input\nFeatures", "d = 33\n(V1–V28, Time,\nAmt, Cyclical)", LIGHT_GRAY, SLATE),
        ("Feature\nEmbedding", "Linear(33→64)\nLayerNorm\nGELU", LIGHT_BLUE, NAVY),
        ("2× Residual\nBlocks", "LN→Lin→GELU\nDropout→Lin\n+ Skip Conn.", LIGHT_BLUE, NAVY),
        ("Behaviour\nAttention (SE)", "Gate 64→16→64\nSigmoid × h\nChannel Weight", LIGHT_AMBER, AMBER),
        ("Anomaly\nBranch", "AE: 64→16→64\nMSE Score e\nAux Loss 0.1", LIGHT_TEAL, TEAL),
        ("Classification\nHead", "Concat [h, e]\nLN→65→32→1\nFocal Loss γ=2", "#EDE9FE", INDIGO),
    ]
    for x, w, (t, s, fc, ec) in zip(xs, ws, items):
        draw_box(ax, x, 0.25, w, 0.50, t, s, fc=fc, ec=ec, ts=8.5, ss=7.0)
    for i in range(len(xs) - 1):
        draw_arrow(ax, xs[i] + ws[i], 0.50, xs[i + 1], 0.50, color=NAVY)
    # Skip connection arrow above residual block
    ax.annotate("", xy=(0.45, 0.76), xytext=(0.33, 0.76),
                arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.2, connectionstyle="arc3,rad=-0.35"))
    ax.text(0.39, 0.84, "identity skip", ha="center", fontsize=6.8, color=CRIMSON)
    ax.text(0.50, 0.09, "Compact footprint packs cleanly into 4 CKKS ciphertexts (8,192 slots each) at ringDim = 16,384", ha="center", fontsize=8.0, color=SLATE)
    save_fig(fig, "fig03_arfin_encoder")


def fig04_mkhe_workflow() -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.91, "Threshold Multiparty CKKS Protocol Workflow (OpenFHE)", ha="center", fontsize=11.5, fontweight="bold", color=NAVY)
    steps = [
        (0.02, "1. CRS & Context", "ringDim = 16,384\nscale = 50 bits\ndepth = 1\nHEStd_128_classic", LIGHT_GRAY, SLATE),
        (0.215, "2. Multiparty\nKeyGen", "Chain sk_1..sk_N\nNo trusted dealer\nJoint pk = Σ pk_i", LIGHT_BLUE, NAVY),
        (0.41, "3. Local Pack\n& Encrypt", "Pack Δw_i into\n4×8,192 slots\nct_i = Enc_pk(Δw_i)", LIGHT_TEAL, TEAL),
        (0.605, "4. Homomorphic\nAggregation", "ct_agg =\nΣ EvalMult(ct_i, p_i)\n(Coordinator)", LIGHT_AMBER, AMBER),
        (0.80, "5. Threshold\nDecrypt", "Lead + Main shares\n(noise flooding)\nDecryptFusion()", "#EDE9FE", INDIGO),
    ]
    for x, t, s, fc, ec in steps:
        draw_box(ax, x, 0.25, 0.175, 0.50, t, s, fc=fc, ec=ec, ts=8.5, ss=7.0)
    for i in range(4):
        draw_arrow(ax, steps[i][0] + 0.175, 0.50, steps[i + 1][0], 0.50, color=NAVY)
    ax.text(0.50, 0.09, "Based on Asharov et al. (2012) & Mouchet et al. (2021) Threshold RLWE — distinct from dynamic-key CDKS evaluation", ha="center", fontsize=7.6, color=SLATE)
    save_fig(fig, "fig04_mkhe_workflow")


def fig05_key_ciphertext() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.93, "Cryptographic Key Shares and Ciphertext Authority Separation", ha="center", fontsize=11.5, fontweight="bold", color=NAVY)
    for i, y in enumerate([0.65, 0.43, 0.21]):
        lab = f"Institution {i+1}" if i < 2 else "Institution N"
        draw_box(ax, 0.04, y, 0.19, 0.16, lab, f"Secret share sk_{i+1 if i<2 else 'N'}\n(NEVER shared)", fc=LIGHT_RED, ec=CRIMSON, ts=8.4, ss=7.0)
        draw_arrow(ax, 0.23, y + 0.08, 0.35, 0.51, color=CRIMSON, lw=1.1, ls="--")
        draw_arrow(ax, 0.49, 0.51, 0.60, y + 0.08, color=TEAL, lw=1.1)
        draw_box(ax, 0.60, y, 0.18, 0.16, f"Partial Dec d_{i+1 if i<2 else 'N'}", "Smudging noise\nadded locally", fc=LIGHT_TEAL, ec=TEAL, ts=8.2, ss=6.8)
        draw_arrow(ax, 0.78, y + 0.08, 0.85, 0.51, color=INDIGO, lw=1.1)

    draw_box(ax, 0.35, 0.38, 0.14, 0.26, "Joint pk\n& ct_agg", "Public info\n512.8 KB\nper chunk", fc=LIGHT_AMBER, ec=AMBER, ts=8.6, ss=7.0)
    draw_box(ax, 0.85, 0.38, 0.12, 0.26, "Fusion", "Recovers\nΣ p_i Δw_i\nonly", fc="#EDE9FE", ec=INDIGO, ts=8.6, ss=7.0)
    ax.text(0.50, 0.07, "Single key share sk_i alone fails decryption (verified error > 1e30 in OpenFHE test suite)", ha="center", fontsize=8.0, color=CRIMSON, fontweight="bold")
    save_fig(fig, "fig05_key_ciphertext")


def fig06_encrypted_aggregation() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.1))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.92, "Adaptive Block-Scheduled Encrypted Aggregation (MK-FedSecure)", ha="center", fontsize=11.5, fontweight="bold", color=NAVY)
    # 4 packed blocks
    block_y = [0.64, 0.48, 0.32, 0.16]
    active = [True, True, False, False]
    for i, (y, act) in enumerate(zip(block_y, active)):
        fc = LIGHT_TEAL if act else LIGHT_GRAY
        ec = TEAL if act else "#94A3B8"
        st = "ACTIVE → Encrypt & Send" if act else "DEFERRED → Residual Buffer"
        draw_box(ax, 0.06, y, 0.28, 0.11, f"Block {i+1} (≤8,192 params)", st, fc=fc, ec=ec, ts=8.2, ss=6.8)
        if act:
            draw_arrow(ax, 0.34, y + 0.055, 0.47, 0.56, color=TEAL, lw=1.3)
        else:
            draw_arrow(ax, 0.34, y + 0.055, 0.47, 0.26, color=SLATE, lw=1.1, ls="--")
    draw_box(ax, 0.47, 0.46, 0.24, 0.25, "Encrypted Round", "2 of 4 active blocks\n50% fewer ciphertexts\nEvalMult + EvalAdd", fc=LIGHT_AMBER, ec=AMBER, ts=8.6, ss=7.0)
    draw_box(ax, 0.47, 0.15, 0.24, 0.22, "Error Feedback", "r_i ← deferred Δw_i\nRe-injected in\nsubsequent round", fc=LIGHT_BLUE, ec=NAVY, ts=8.4, ss=7.0)
    draw_box(ax, 0.78, 0.32, 0.18, 0.36, "Global\nUpdate", "Threshold\nDecrypt +\nFusion\n(All shares)", fc="#EDE9FE", ec=INDIGO, ts=8.8, ss=7.1)
    draw_arrow(ax, 0.71, 0.58, 0.78, 0.52, color=INDIGO, lw=1.4)
    ax.text(0.50, 0.05, "Data-independent round-robin block scheduling reduces HE latency & bandwidth without leaking gradient locations", ha="center", fontsize=7.6, color=SLATE)
    save_fig(fig, "fig06_encrypted_aggregation")


def fig07_end_to_end_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(9.5, 3.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.90, "End-to-End Experimental & Validation Pipeline", ha="center", fontsize=11.5, fontweight="bold", color=NAVY)
    xs = [0.02, 0.185, 0.35, 0.515, 0.68, 0.845]
    items = [
        ("Raw Data", "ULB Credit Card\n284,807 tx", LIGHT_GRAY, SLATE),
        ("Clean & Split", "180,000 unique\nTemporal 70/15/15", LIGHT_BLUE, NAVY),
        ("FL Partition", "N=8 Banks\nIID & Dir. α=0.5/0.2", LIGHT_BLUE, NAVY),
        ("Local + HE", "AR-FIN Training\nOpenFHE tCKKS", LIGHT_TEAL, TEAL),
        ("Evaluation", "PR/ROC-AUC, F1\nMIA & Crypto Err", LIGHT_AMBER, AMBER),
        ("Validation", "Bootstrap CIs\nWilcoxon/Friedman", "#EDE9FE", INDIGO),
    ]
    for x, (t, s, fc, ec) in zip(xs, items):
        draw_box(ax, x, 0.24, 0.135, 0.48, t, s, fc=fc, ec=ec, ts=8.4, ss=6.9)
    for i in range(5):
        draw_arrow(ax, xs[i] + 0.135, 0.48, xs[i + 1], 0.48, color=NAVY)
    save_fig(fig, "fig07_end_to_end_pipeline")


def fig08_convergence(fl_hist: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    palette = {
        "FedAvg": SLATE, "FedProx": "#0284C7", "SCAFFOLD": "#7C3AED",
        "SecAgg": "#64748B", "SingleKey-CKKS": AMBER,
        "Threshold-MK-CKKS": TEAL, "MK-FedSecure": CRIMSON,
    }
    for label, h in fl_hist.items():
        lw = 2.4 if label == "MK-FedSecure" else 1.4
        ls = "-" if label in ("MK-FedSecure", "Threshold-MK-CKKS", "FedAvg") else "--"
        axes[0].plot(h["round"], h["val_pr_auc"], label=label, color=palette.get(label, NAVY), linewidth=lw, linestyle=ls)
        axes[1].plot(h["round"], h["val_f1"], label=label, color=palette.get(label, NAVY), linewidth=lw, linestyle=ls)
    axes[0].set_title("Validation PR-AUC Convergence"); axes[0].set_xlabel("Communication Round"); axes[0].set_ylabel("PR-AUC"); axes[0].grid(True)
    axes[1].set_title("Validation Fraud-Class F1 Convergence"); axes[1].set_xlabel("Communication Round"); axes[1].set_ylabel("Fraud F1-Score"); axes[1].grid(True)
    axes[1].legend(fontsize=7.6, loc="lower right", ncol=1)
    fig.tight_layout()
    save_fig(fig, "fig08_convergence")


def fig09_roc_curves(preds: np.lib.npyio.NpzFile) -> None:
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


def fig10_pr_curves(preds: np.lib.npyio.NpzFile) -> None:
    from sklearn.metrics import average_precision_score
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
    ax.axhline(y.mean(), color="k", linestyle=":", linewidth=0.9, alpha=0.6, label=f"Baseline ({y.mean()*100:.2f}%)")
    ax.set_title("Precision-Recall Curves on Held-Out Future Test Set")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.03); ax.grid(True); ax.legend(loc="lower left", fontsize=8.2)
    save_fig(fig, "fig10_pr_curves")


def fig11_confusion_matrix(fl_res: dict) -> None:
    r = fl_res["MK-FedSecure"][0]
    cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    fig, ax = plt.subplots(figsize=(5.0, 4.3))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            col = "white" if val > cm.max() * 0.5 else "#0F172A"
            ax.text(j, i, f"{val:,}", ha="center", va="center", fontsize=13, fontweight="bold", color=col)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Legit", "Pred: Fraud"]); ax.set_yticklabels(["Actual: Legit", "Actual: Fraud"])
    ax.set_title(f"MK-FedSecure Confusion Matrix\n(F1={r['fraud_f1']:.3f}, Recall={r['recall']:.3f}, FPR={r['fpr']*100:.3f}%)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, "fig11_confusion_matrix")


def fig12_he_latency(crypto: dict) -> None:
    # Use N=8 from client scalability benchmark
    row8 = [x for x in crypto["client_scalability"] if x["n_clients"] == 8][0]
    s = row8["single"]; m = row8["multiparty"]; a = row8["secagg"]
    labels = ["SecAgg\n(Masking)", "Single-Key\nCKKS (OpenFHE)", "Threshold\nMK-CKKS (N=8)"]
    enc = [a["mask_ms"], s["total_enc_ms"], m["total_enc_ms"]]
    ev = [a["eval_ms"], s["eval_ms"], m["eval_ms"]]
    dec = [0.0, s["total_dec_ms"], m["total_dec_ms"] + m["fusion_ms"]]

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    x = np.arange(len(labels))
    b1 = ax.bar(x, enc, width=0.52, label="Encrypt / Mask", color=NAVY)
    b2 = ax.bar(x, ev, width=0.52, bottom=enc, label="Homomorphic Eval / Sum", color=AMBER)
    b3 = ax.bar(x, dec, width=0.52, bottom=np.array(enc) + np.array(ev), label="Decrypt + Fusion", color=TEAL)
    totals = np.array(enc) + np.array(ev) + np.array(dec)
    for i, t in enumerate(totals):
        ax.text(i, t + 4, f"{t:.1f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Round Latency (ms) — 25,731 AR-FIN Parameters")
    ax.set_title("Cryptographic Aggregation Latency Breakdown (HEStd_128_classic)")
    ax.grid(axis="y"); ax.legend(fontsize=8.5)
    save_fig(fig, "fig12_he_latency")


def fig13_comm_overhead(fl_res: dict) -> None:
    labels = list(fl_res.keys())
    comms = [np.mean([r["total_comm_mb"] for r in fl_res[k]]) for k in labels]
    colors = [CRIMSON if k == "MK-FedSecure" else (TEAL if "CKKS" in k else SLATE) for k in labels]
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(len(labels))
    bars = ax.bar(x, comms, color=colors, width=0.58)
    for b, v in zip(bars, comms):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Total Upload Communication (MB, 15 Rounds)")
    ax.set_title("Total Client-to-Coordinator Communication Volume")
    ax.grid(axis="y")
    save_fig(fig, "fig13_comm_overhead")


def fig14_accuracy_vs_he_cost(fl_res: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for k, runs in fl_res.items():
        pr = np.mean([r["pr_auc"] for r in runs])
        comm = np.mean([r["total_comm_mb"] for r in runs])
        he_s = np.mean([r["total_he_sec"] for r in runs])
        col = CRIMSON if k == "MK-FedSecure" else (TEAL if "MK-CKKS" in k else (AMBER if "Single" in k else NAVY))
        sz = 160 if k == "MK-FedSecure" else 100
        ax.scatter(comm, pr, s=sz, color=col, edgecolor="white", linewidth=1.2, zorder=4)
        offset_y = 0.004 if k != "Threshold-MK-CKKS" else -0.008
        ax.annotate(f"{k}\n(HE: {he_s:.2f}s)", (comm, pr), xytext=(8, 4 if offset_y > 0 else -18),
                    textcoords="offset points", fontsize=7.6, color="#0F172A")
    ax.set_xlabel("Total Upload Communication (MB)")
    ax.set_ylabel("Test PR-AUC (Mean across 3 Seeds)")
    ax.set_title("Predictive Performance vs. Communication & Encryption Cost")
    ax.grid(True)
    save_fig(fig, "fig14_accuracy_vs_he_cost")


def fig15_iid_vs_noniid(het: dict) -> None:
    regimes = ["IID", "NonIID_a0.5", "Severe_a0.2"]
    disp = ["IID", "Non-IID (α=0.5)", "Severe Non-IID (α=0.2)"]
    methods = ["FedAvg", "FedProx", "MK-FedSecure"]
    cols = [SLATE, AMBER, CRIMSON]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(len(regimes)); w = 0.25
    for i, (m, c) in enumerate(zip(methods, cols)):
        vals = [het["heterogeneity"][r][m]["pr_auc"] for r in regimes]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, label=m, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x); ax.set_xticklabels(disp)
    ax.set_ylabel("Test PR-AUC"); ax.set_ylim(0, 1.0)
    ax.set_title("Robustness Across Institutional Data Heterogeneity Regimes")
    ax.grid(axis="y"); ax.legend(fontsize=8.6)
    save_fig(fig, "fig15_iid_vs_noniid")


def fig16_ablation(abl: dict) -> None:
    labels = [k.replace("_", " ") for k in abl.keys()]
    short = ["Full\nMK-FedSec", "No Block\nSched.", "No Adapt.\nWeights", "No Prox.\nTerm",
             "No Resid.\nBlocks", "No SE\nAttn.", "No Anom.\nBranch", "With DP\n(σ=0.02)"]
    pr = [abl[k]["pr_auc"] for k in abl.keys()]
    f1 = [abl[k]["fraud_f1"] for k in abl.keys()]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(short)); w = 0.36
    ax.bar(x - w / 2, pr, width=w, label="Test PR-AUC", color=NAVY)
    ax.bar(x + w / 2, f1, width=w, label="Fraud F1-Score", color=TEAL)
    for i, (vp, vf) in enumerate(zip(pr, f1)):
        ax.text(i - w / 2, vp + 0.01, f"{vp:.2f}", ha="center", fontsize=6.9)
        ax.text(i + w / 2, vf + 0.01, f"{vf:.2f}", ha="center", fontsize=6.9)
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8.0)
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.05)
    ax.set_title("Ablation Study of MK-FedSecure Architectural & Cryptographic Components")
    ax.grid(axis="y"); ax.legend(fontsize=8.6)
    save_fig(fig, "fig16_ablation")


def fig17_mia_evaluation(priv: dict) -> None:
    mia = priv["mia"]
    labels = list(mia.keys())
    aucs = [mia[k]["mia_auc"] for k in labels]
    advs = [mia[k]["mia_adv"] for k in labels]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    x = np.arange(len(labels))
    cols = [NAVY, SLATE, CRIMSON, TEAL, AMBER][:len(labels)]
    axes[0].bar(x, aucs, color=cols, width=0.58)
    axes[0].axhline(0.5, color="k", linestyle="--", linewidth=1.0, label="Ideal Random (0.5)")
    axes[0].set_ylim(0.35, 0.75); axes[0].set_xticks(x)
    axes[0].set_xticklabels([l.replace("_", "\n") for l in labels], fontsize=7.6)
    axes[0].set_ylabel("MIA Attack ROC-AUC"); axes[0].set_title("Membership Inference AUC"); axes[0].grid(axis="y"); axes[0].legend(fontsize=8)

    axes[1].bar(x, advs, color=cols, width=0.58)
    axes[1].set_xticks(x); axes[1].set_xticklabels([l.replace("_", "\n") for l in labels], fontsize=7.6)
    axes[1].set_ylabel("Attack Advantage  2|AUC - 0.5|"); axes[1].set_title("Membership Inference Advantage"); axes[1].grid(axis="y")
    fig.tight_layout()
    save_fig(fig, "fig17_mia_evaluation")


def fig18_client_scalability(crypto: dict) -> None:
    rows = crypto["client_scalability"]
    ns = [r["n_clients"] for r in rows]
    mk_ms = [r["multiparty"]["total_round_ms"] for r in rows]
    sg_ms = [r["single"]["total_round_ms"] for r in rows]
    sa_ms = [r["secagg"]["total_round_ms"] for r in rows]
    mk_mb = [r["multiparty"]["total_ct_bytes_sent"] / (1024 * 1024) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.1))
    axes[0].plot(ns, mk_ms, "o-", color=CRIMSON, linewidth=2.0, label="Threshold MK-CKKS")
    axes[0].plot(ns, sg_ms, "s--", color=TEAL, linewidth=1.7, label="Single-Key CKKS")
    axes[0].plot(ns, sa_ms, "^:", color=SLATE, linewidth=1.6, label="SecAgg Masking")
    axes[0].set_xlabel("Number of Participating Institutions (N)")
    axes[0].set_ylabel("Aggregation Round Latency (ms)")
    axes[0].set_title("Cryptographic Round Latency Scaling")
    axes[0].grid(True); axes[0].legend(fontsize=8.3)

    axes[1].plot(ns, mk_mb, "o-", color=NAVY, linewidth=2.0, label="Threshold MK-CKKS Upload")
    axes[1].set_xlabel("Number of Participating Institutions (N)")
    axes[1].set_ylabel("Per-Round Ciphertext Upload (MB)")
    axes[1].set_title("Linear Ciphertext Communication Scaling (Full Model)")
    axes[1].grid(True); axes[1].legend(fontsize=8.3)
    fig.tight_layout()
    save_fig(fig, "fig18_client_scalability")


def main() -> None:
    # Architecture diagrams (always valid)
    fig01_architecture()
    fig02_fl_workflow()
    fig03_arfin_encoder()
    fig04_mkhe_workflow()
    fig05_key_ciphertext()
    fig06_encrypted_aggregation()
    fig07_end_to_end_pipeline()

    # Data-driven figures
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

    print(f"Generated all 18 figures (PDF + PNG) in {FIGS}")


if __name__ == "__main__":
    main()
