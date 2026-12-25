# Scientific Figure Audit, Redesign & Consistency Report — MK-FedSecure

## Deliverable 1: Figure-by-Figure Audit Report

| Figure | Scientific Accuracy | Visual Quality (Before → After) | Main Defects Found | Action Taken |
|---|---|---|---|---|
| **Fig. 1** (`fig01_architecture`) | Verified (6 layers, `HEStd_128_classic`, OpenFHE boundary) | Crowded → **Publication-ready** | `pad=0.015` inflated boxes; top boundary label grazed arrow; bottom note touched Layer 1 | Reduced padding (`pad=0.004`), widened vertical margin, added clean label backing |
| **Fig. 2** (`fig02_fl_workflow`) | Verified (`N=8`, local `sk_i`, `ct_agg`, threshold fusion) | Overlapping → **Publication-ready** | Broadcast arrow cut across text label; `"Banks 4–8 (Consortium)"` kissed box borders | Elevated broadcast line above all boxes with pill label; wrapped bank label; fixed `zorder` arrowheads |
| **Fig. 3** (`fig03_arfin_encoder`) | Verified (`d=33`, `64`, 2× ResBlocks, SE, AE, `25,731` params) | Tight → **Publication-ready** | Adjacent boxes swallowed horizontal arrows | Added inter-stage gaps, crisp arrowheads, skip arc, and dashed latent bypass vector `h` |
| **Fig. 4** (`fig04_mkhe_workflow`) | Verified (5-stage OpenFHE Threshold Multiparty CKKS) | Tight → **Publication-ready** | Adjacent boxes touched, hiding arrow shafts | Separated 5 stages evenly with visible arrowheads; updated caption reference to Mouchet et al. (2021) |
| **Fig. 5** (`fig05_key_ciphertext`) | Verified (no single-share decrypt, `error = 1e30`) | Crowded → **Publication-ready** | Title touched subtitle in `Joint pk`; arrowheads hidden behind boxes | Added dashed `SECRET KEY DOMAIN` region, increased vertical text spacing, explicit `zorder=5` arrows |
| **Fig. 6** (`fig06_encrypted_aggregation`) | Verified (4 blocks, 2 active, residual buffer `r_i`) | Good → **Publication-ready** | Minor text tightness in `Global Update` box | Adjusted `title_y`/`sub_y` ratios and arrow shrinkage |
| **Fig. 7** (`fig07_end_to_end_pipeline`) | Verified (284,807 raw → 180,000 unique → 70/15/15 temporal) | Tight → **Publication-ready** | Adjacent stage boxes touched | Widened gaps for crisp visible arrows |
| **Fig. 8** (`fig08_convergence`) | Verified against `federated_histories.json` | Good → **Publication-ready** | Exported SVG added | Re-exported SVG + PDF + 300 DPI PNG |
| **Fig. 9** (`fig09_roc_curves`) | Verified against `test_predictions.npz` (`n=27,001`) | Good → **Publication-ready** | Exported SVG added | Re-exported SVG + PDF + 300 DPI PNG |
| **Fig. 10** (`fig10_pr_curves`) | Verified (`0.1518%` test prevalence) | Good → **Publication-ready** | Exported SVG added | Re-exported SVG + PDF + 300 DPI PNG |
| **Fig. 11** (`fig11_confusion_matrix`) | Verified (`TP=33, FP=3, TN=26,957, FN=8`, `FPR=0.011%`) | Good → **Publication-ready** | Expanded axis labels to `Predicted:`/`Actual:` | Updated labels & exported SVG + PDF + 300 DPI PNG |
| **Fig. 12** (`fig12_he_latency`) | Verified against `crypto_benchmarks.json` (`N=8`) | Good → **Publication-ready** | Slightly tight top margin | Raised `ylim` to `1.18×` max bar height; exported SVG + PDF + PNG |
| **Fig. 13** (`fig13_comm_overhead`) | Verified (`240.40` → `144.24 MB`, `-40.0%`) | Good → **Publication-ready** | Slightly tight top bar label | Raised `ylim` to `1.16×`; exported SVG + PDF + PNG |
| **Fig. 14** (`fig14_accuracy_vs_he_cost`) | Verified against `federated_results.json` (3 seeds) | **Defective (overlaps)** → **Publication-ready** | `FedAvg`/`SecAgg` labels overlapped; `MK-FedSecure` clipped top spine | Expanded `xlim(0,268)`/`ylim(0.7855,0.8205)`, added collision-free offsets & leader lines |
| **Fig. 15** (`fig15_iid_vs_noniid`) | Verified against `heterogeneity_dropout.json` | Good → **Publication-ready** | Exported SVG added | Adjusted `ylim(0,0.96)` & legend placement |
| **Fig. 16** (`fig16_ablation`) | Verified against Table 5 (`ablation_results.json`) | Good → **Publication-ready** | 2-decimal labels hid small differences (`0.809` vs `0.808`) | Upgraded to 3-decimal labels (`0.809`, `0.857`, etc.) |
| **Fig. 17** (`fig17_mia_evaluation`) | Verified against `privacy_attacks.json` | Good → **Publication-ready** | Slightly tight `ylim` | Adjusted `ylim` for headroom; exported SVG + PDF + PNG |
| **Fig. 18** (`fig18_client_scalability`) | Verified (`N=2..12`: `55.8–318.5 ms`, `4.2–25.2 MB`) | Good → **Publication-ready** | Exported SVG added | Re-exported SVG + PDF + 300 DPI PNG |

---

## Deliverable 2 & 3: Exported Formats (All 18 Figures)
- **Editable Vector SVG:** `results/figures/fig01_*.svg` through `fig18_*.svg` (`svg.fonttype = 'none'` so text remains editable in Inkscape/Illustrator)
- **Vector PDF:** `results/figures/fig01_*.pdf` through `fig18_*.pdf`
- **High-Resolution Raster PNG (300 DPI):** `results/figures/fig01_*.png` through `fig18_*.png`

---

## Deliverable 4 & 5: Consistency & Quality Check
- [x] **No overlapping elements** verified visually on redesigned Figures 1, 2, 3, 5, and 14.
- [x] **No text overflow / clipped borders** across all 18 figures.
- [x] **Consistent restrained academic colour palette** (Navy `#1B365D`, Teal `#0F766E`, Amber `#B45309`, Crimson `#991B1B`, Indigo `#3730A3`, Slate `#475569`).
- [x] **100% data agreement** with `results/metrics/*.json`, Tables 1–5, Equations (1)–(7), and manuscript text.
- [x] **Zero experimental numbers altered** during redesign.
- [x] **All 18 figures embedded** in both `paper/manuscript.pdf` and `paper/manuscript.docx`.
