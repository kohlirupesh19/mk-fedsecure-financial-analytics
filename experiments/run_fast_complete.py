"""Complete, fast, crash-proof reproducible experiment suite for MK-FedSecure.

Runs XGBoost/LightGBM in isolated subprocesses to avoid macOS libomp conflicts
with PyTorch, saves every section incrementally to results/metrics/, and runs
GENUINE OpenFHE Threshold Multiparty CKKS in-the-loop for all HE experiments.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.cryptography.openfhe_ckks import run_openfhe_aggregation, run_secagg_pairwise_masking
from src.evaluation.metrics import (
    compute_classification_metrics,
    find_best_threshold,
    paired_bootstrap_ci,
)
from src.federated.fl_engine import (
    build_arfin,
    predict_probs,
    run_federated_experiment,
    set_seed,
    train_local_epochs,
)
from src.models.ar_fin import (
    FTTransformer,
    FraudAutoencoder,
    SimpleMLP,
    count_parameters,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
TABLES_DIR = RESULTS_DIR / "tables"
STATS_DIR = RESULTS_DIR / "statistical_tests"
for d in [METRICS_DIR, TABLES_DIR, STATS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026]
NUM_ROUNDS = 15
LOCAL_EPOCHS = 2


def save_json(name: str, obj) -> None:
    with open(METRICS_DIR / name, "w") as f:
        json.dump(obj, f, indent=2)


def load_data():
    d = np.load(ROOT / "data" / "processed" / "creditcard_180k_splits.npz", allow_pickle=True)
    X_train, y_train = d["X_train"], d["y_train"]
    X_val, y_val = d["X_val"], d["y_val"]
    X_test, y_test = d["X_test"], d["y_test"]
    parts = {
        "iid_n8": dict(np.load(ROOT / "data" / "partitions" / "iid_n8.npz")),
        "non_iid_a05_n8": dict(np.load(ROOT / "data" / "partitions" / "non_iid_a05_n8.npz")),
        "non_iid_a02_n8": dict(np.load(ROOT / "data" / "partitions" / "non_iid_a02_n8.npz")),
    }
    return X_train, y_train, X_val, y_val, X_test, y_test, parts


def run_gbdt_subprocess(kind: str) -> tuple[list[dict], np.ndarray]:
    """Run XGBoost or LightGBM in a clean subprocess to prevent macOS libomp clash."""
    out_probs = METRICS_DIR / f"_tmp_{kind}_probs.npy"
    code = f"""
import json, time, numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score, matthews_corrcoef, accuracy_score, confusion_matrix
d = np.load(r'{ROOT}/data/processed/creditcard_180k_splits.npz')
X_tr, y_tr, X_va, y_va, X_te, y_te = d['X_train'], d['y_train'], d['X_val'], d['y_val'], d['X_test'], d['y_test']
spw = float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1))

def best_t(yv, pv):
    best_t, best_v = 0.5, -1.0
    grid = np.unique(np.concatenate([np.linspace(0.05, 0.95, 91), np.quantile(pv, np.linspace(0.95, 0.9999, 60))]))
    for t in grid:
        pr = (pv >= t).astype(int)
        if pr.sum() == 0: continue
        s = f1_score(yv, pr, zero_division=0)
        if s > best_v: best_v, best_t = s, float(t)
    return best_t

def mets(yt, pt, thr):
    yp = (pt >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0,1]).ravel()
    return {{
        'threshold': float(thr),
        'accuracy': float(accuracy_score(yt, yp)),
        'precision': float(precision_score(yt, yp, zero_division=0)),
        'recall': float(recall_score(yt, yp, zero_division=0)),
        'fraud_f1': float(f1_score(yt, yp, zero_division=0)),
        'macro_f1': float(f1_score(yt, yp, average='macro', zero_division=0)),
        'roc_auc': float(roc_auc_score(yt, pt)),
        'pr_auc': float(average_precision_score(yt, pt)),
        'mcc': float(matthews_corrcoef(yt, yp)),
        'fpr': float(fp/(fp+tn)), 'fnr': float(fn/(fn+tp)),
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
    }}

runs = []
for s in [42, 123, 2026]:
    t0 = time.perf_counter()
    if '{kind}' == 'xgb':
        import xgboost as xgb
        clf = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                                scale_pos_weight=np.sqrt(spw), subsample=0.8, colsample_bytree=0.8,
                                eval_metric='aucpr', random_state=s, n_jobs=4, verbosity=0)
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    else:
        import lightgbm as lgb
        clf = lgb.LGBMClassifier(n_estimators=200, max_depth=6, num_leaves=31, min_child_samples=40,
                                 learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                 reg_lambda=1.0, random_state=s, n_jobs=4, verbose=-1)
        clf.fit(X_tr, y_tr)
    vp = clf.predict_proba(X_va)[:, 1]
    tp = clf.predict_proba(X_te)[:, 1]
    m = mets(y_te, tp, best_t(y_va, vp))
    m['wall_sec'] = float(time.perf_counter() - t0)
    runs.append(m)
    if s == 42:
        np.save(r'{out_probs}', tp)
print(json.dumps(runs))
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    runs = json.loads(res.stdout.strip().splitlines()[-1])
    probs = np.load(out_probs)
    out_probs.unlink(missing_ok=True)
    return runs, probs


def train_torch_cent(model, X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=12, batch_size=1024, lr=1e-3, seed=42):
    set_seed(seed)
    t0 = time.perf_counter()
    pos_w = float(np.clip((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1) * 0.05, 4.0, 20.0))
    train_local_epochs(model, X_tr, y_tr, epochs=epochs, lr=lr, batch_size=batch_size, pos_weight=pos_w)
    wall = time.perf_counter() - t0
    vp = predict_probs(model, X_va)
    thr = find_best_threshold(y_va, vp)
    tp = predict_probs(model, X_te)
    m = compute_classification_metrics(y_te, tp, threshold=thr)
    m["wall_sec"] = float(wall)
    m["n_params"] = int(count_parameters(model))
    return m, tp


def main():
    t_all = time.perf_counter()
    X_tr, y_tr, X_va, y_va, X_te, y_te, parts = load_data()
    p_non_iid = parts["non_iid_a05_n8"]

    # [1] Centralised Classical & Deep Baselines
    print("=== [1/7] Centralised Baselines ===", flush=True)
    cent_res, cent_probs = {}, {}

    t0 = time.perf_counter()
    lr_clf = LogisticRegression(max_iter=500, class_weight="balanced", C=1.0, random_state=42)
    lr_clf.fit(X_tr, y_tr)
    vp = lr_clf.predict_proba(X_va)[:, 1]
    tp = lr_clf.predict_proba(X_te)[:, 1]
    m = compute_classification_metrics(y_te, tp, threshold=find_best_threshold(y_va, vp))
    m["wall_sec"] = float(time.perf_counter() - t0)
    cent_res["LogisticRegression"] = [m]
    cent_probs["LogisticRegression"] = tp
    print(f"  LogisticRegression: PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} F1={m['fraud_f1']:.4f}", flush=True)

    rf_runs = []
    for s in SEEDS:
        t0 = time.perf_counter()
        rf = RandomForestClassifier(n_estimators=150, max_depth=14, class_weight="balanced_subsample", n_jobs=-1, random_state=s)
        rf.fit(X_tr, y_tr)
        vp = rf.predict_proba(X_va)[:, 1]
        tp = rf.predict_proba(X_te)[:, 1]
        m = compute_classification_metrics(y_te, tp, threshold=find_best_threshold(y_va, vp))
        m["wall_sec"] = float(time.perf_counter() - t0)
        rf_runs.append(m)
        if s == SEEDS[0]: cent_probs["RandomForest"] = tp
    cent_res["RandomForest"] = rf_runs
    print(f"  RandomForest:       PR-AUC={np.mean([r['pr_auc'] for r in rf_runs]):.4f} ROC-AUC={np.mean([r['roc_auc'] for r in rf_runs]):.4f} F1={np.mean([r['fraud_f1'] for r in rf_runs]):.4f}", flush=True)

    for label, kind in [("XGBoost", "xgb"), ("LightGBM", "lgb")]:
        runs, probs = run_gbdt_subprocess(kind)
        cent_res[label] = runs
        cent_probs[label] = probs
        print(f"  {label:18s}: PR-AUC={np.mean([r['pr_auc'] for r in runs]):.4f} ROC-AUC={np.mean([r['roc_auc'] for r in runs]):.4f} F1={np.mean([r['fraud_f1'] for r in runs]):.4f}", flush=True)

    # Unsupervised Autoencoder
    ae_runs = []
    X_legit = X_tr[y_tr == 0]
    for s in SEEDS:
        set_seed(s)
        t0 = time.perf_counter()
        ae = FraudAutoencoder(input_dim=X_tr.shape[1])
        opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
        ae.train()
        for _ in range(8):
            perm = np.random.permutation(len(X_legit))
            for i in range(0, len(X_legit), 1024):
                xb = torch.from_numpy(X_legit[perm[i : i + 1024]].astype(np.float32))
                opt.zero_grad()
                ((ae(xb) - xb) ** 2).mean().backward()
                opt.step()
        ae.eval()
        with torch.no_grad():
            vr = ((ae(torch.from_numpy(X_va)) - torch.from_numpy(X_va)) ** 2).mean(dim=1).numpy()
            tr = ((ae(torch.from_numpy(X_te)) - torch.from_numpy(X_te)) ** 2).mean(dim=1).numpy()
        mx = float(np.quantile(vr, 0.9999)) + 1e-8
        vp = np.clip(vr / mx, 0.0, 1.0)
        tp = np.clip(tr / mx, 0.0, 1.0)
        m = compute_classification_metrics(y_te, tp, threshold=find_best_threshold(y_va, vp))
        m["wall_sec"] = float(time.perf_counter() - t0)
        ae_runs.append(m)
        if s == SEEDS[0]: cent_probs["Autoencoder"] = tp
    cent_res["Autoencoder"] = ae_runs
    print(f"  Autoencoder:        PR-AUC={np.mean([r['pr_auc'] for r in ae_runs]):.4f} ROC-AUC={np.mean([r['roc_auc'] for r in ae_runs]):.4f} F1={np.mean([r['fraud_f1'] for r in ae_runs]):.4f}", flush=True)

    # SimpleMLP, FT-Transformer (compact batch=2048, 3 epochs), Centralised AR-FIN
    for name, builder, eps, bs in [
        ("SimpleMLP", lambda: SimpleMLP(input_dim=X_tr.shape[1]), 12, 1024),
        ("FT-Transformer", lambda: FTTransformer(input_dim=X_tr.shape[1]), 3, 2048),
        ("Centralised_AR-FIN", lambda: build_arfin(input_dim=X_tr.shape[1]), 12, 1024),
    ]:
        runs = []
        seeds_use = [42] if name == "FT-Transformer" else SEEDS
        for s in seeds_use:
            m, tp = train_torch_cent(builder(), X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=eps, batch_size=bs, seed=s)
            runs.append(m)
            if s == seeds_use[0]: cent_probs[name] = tp
        cent_res[name] = runs
        print(f"  {name:18s}: PR-AUC={np.mean([r['pr_auc'] for r in runs]):.4f} ROC-AUC={np.mean([r['roc_auc'] for r in runs]):.4f} F1={np.mean([r['fraud_f1'] for r in runs]):.4f} params={runs[0]['n_params']}", flush=True)
    save_json("centralised_results.json", cent_res)

    # [2] Local-only training per bank
    print("\n=== [2/7] Local-Only Training (N=8 Non-IID) ===", flush=True)
    local_res = []
    for ci, k in enumerate(sorted(p_non_iid.keys())):
        idxs = p_non_iid[k]
        m, _ = train_torch_cent(build_arfin(input_dim=X_tr.shape[1]), X_tr[idxs], y_tr[idxs], X_va, y_va, X_te, y_te, epochs=12, seed=42 + ci)
        m["client"] = k; m["n_train"] = int(len(idxs)); m["n_fraud"] = int(y_tr[idxs].sum())
        local_res.append(m)
        print(f"  {k} (n={len(idxs):5d}, f={int(y_tr[idxs].sum()):3d}): PR-AUC={m['pr_auc']:.4f} F1={m['fraud_f1']:.4f}", flush=True)
    save_json("local_only_results.json", local_res)

    # [3] Federated & Cryptographic Protocol Comparisons (3 seeds, genuine OpenFHE!)
    print("\n=== [3/7] Federated & Cryptographic Protocols (3 Seeds, Non-IID alpha=0.5, N=8) ===", flush=True)
    configs = [
        ("FedAvg", dict(method="fedavg", use_he_in_loop=False, sparse_block_ratio=1.0, use_adaptive_weights=False)),
        ("FedProx", dict(method="fedprox", use_he_in_loop=False, sparse_block_ratio=1.0, use_adaptive_weights=False)),
        ("SCAFFOLD", dict(method="scaffold", use_he_in_loop=False, sparse_block_ratio=1.0, use_adaptive_weights=False)),
        ("SecAgg", dict(method="secagg", use_he_in_loop=False, sparse_block_ratio=1.0, use_adaptive_weights=False)),
        ("SingleKey-CKKS", dict(method="single_key_he", use_he_in_loop=True, sparse_block_ratio=1.0, use_adaptive_weights=False)),
        ("Threshold-MK-CKKS", dict(method="multi_key_he", use_he_in_loop=True, sparse_block_ratio=1.0, use_adaptive_weights=False)),
        ("MK-FedSecure", dict(method="mk_fedsecure", use_he_in_loop=True, sparse_block_ratio=0.5, use_adaptive_weights=True)),
    ]
    fl_res, fl_probs, fl_hist = {}, {}, {}
    for label, kw in configs:
        runs = []
        for s in SEEDS:
            res = run_federated_experiment(
                X_tr, y_tr, p_non_iid, X_va, y_va, X_te, y_te,
                num_rounds=NUM_ROUNDS, local_epochs=LOCAL_EPOCHS, seed=s, **kw,
            )
            runs.append({
                "seed": s, **res["test_metrics"],
                "total_comm_mb": res["total_comm_mb"],
                "total_he_sec": res["total_he_sec"],
                "total_wall_sec": res["total_wall_sec"],
                "max_approx_err": float(max(res["history"]["max_approx_err"])),
            })
            if s == SEEDS[0]:
                fl_probs[label] = res["test_probs"]
                fl_hist[label] = res["history"]
        fl_res[label] = runs
        print(
            f"  {label:18s}: PR-AUC={np.mean([r['pr_auc'] for r in runs]):.4f}±{np.std([r['pr_auc'] for r in runs]):.4f} "
            f"ROC-AUC={np.mean([r['roc_auc'] for r in runs]):.4f} F1={np.mean([r['fraud_f1'] for r in runs]):.4f} "
            f"Comm={np.mean([r['total_comm_mb'] for r in runs]):6.2f}MB HE={np.mean([r['total_he_sec'] for r in runs]):4.2f}s",
            flush=True,
        )
    save_json("federated_results.json", fl_res)
    save_json("federated_histories.json", fl_hist)

    # [4] Non-IID heterogeneity & Client dropout
    print("\n=== [4/7] Non-IID Heterogeneity & Client Dropout ===", flush=True)
    het = {}
    for reg_name, pkey in [("IID", "iid_n8"), ("NonIID_a0.5", "non_iid_a05_n8"), ("Severe_a0.2", "non_iid_a02_n8")]:
        het[reg_name] = {}
        for label, method, adaptive, sparse in [
            ("FedAvg", "fedavg", False, 1.0),
            ("FedProx", "fedprox", False, 1.0),
            ("MK-FedSecure", "mk_fedsecure", True, 0.5),
        ]:
            res = run_federated_experiment(
                X_tr, y_tr, parts[pkey], X_va, y_va, X_te, y_te,
                method=method, num_rounds=NUM_ROUNDS, local_epochs=LOCAL_EPOCHS, seed=42,
                use_adaptive_weights=adaptive, sparse_block_ratio=sparse,
                use_he_in_loop=(label == "MK-FedSecure"),
            )
            het[reg_name][label] = {**res["test_metrics"], "total_comm_mb": res["total_comm_mb"], "total_he_sec": res["total_he_sec"]}
            print(f"  {reg_name:12s} | {label:12s}: PR-AUC={res['test_metrics']['pr_auc']:.4f} F1={res['test_metrics']['fraud_f1']:.4f}", flush=True)

    dropout = {}
    for dr in [0.0, 0.25, 0.50]:
        res = run_federated_experiment(
            X_tr, y_tr, p_non_iid, X_va, y_va, X_te, y_te,
            method="mk_fedsecure", num_rounds=NUM_ROUNDS, local_epochs=LOCAL_EPOCHS, seed=42,
            dropout_rate=dr, sparse_block_ratio=0.5, use_adaptive_weights=True, use_he_in_loop=True,
        )
        dropout[str(dr)] = {**res["test_metrics"], "total_comm_mb": res["total_comm_mb"], "total_he_sec": res["total_he_sec"]}
        print(f"  Dropout {int(dr*100):2d}% | MK-FedSecure: PR-AUC={res['test_metrics']['pr_auc']:.4f} F1={res['test_metrics']['fraud_f1']:.4f}", flush=True)
    save_json("heterogeneity_dropout.json", {"heterogeneity": het, "dropout": dropout})

    # [5] Cryptographic parameter sensitivity & client scalability
    print("\n=== [5/7] Cryptographic Benchmarks (OpenFHE) ===", flush=True)
    rng = np.random.default_rng(42)
    vec_len = 25731
    u8 = rng.normal(0.0, 0.05, size=(8, vec_len))
    w8 = np.ones(8) / 8.0
    param_bench = []
    for cfg in [
        {"ring_dim": 8192, "scale_mod": 40, "first_mod": 50, "mult_depth": 1},
        {"ring_dim": 16384, "scale_mod": 50, "first_mod": 60, "mult_depth": 1},
        {"ring_dim": 16384, "scale_mod": 50, "first_mod": 60, "mult_depth": 2},
        {"ring_dim": 32768, "scale_mod": 59, "first_mod": 60, "mult_depth": 1},
    ]:
        try:
            _, mm = run_openfhe_aggregation(u8, w8, mode="multiparty", verify_wrong_key=True, **cfg)
            param_bench.append(mm)
            print(f"  ring={cfg['ring_dim']:5d} scale={cfg['scale_mod']} depth={cfg['mult_depth']}: round={mm['total_round_ms']:7.1f}ms ct={mm['ct_bytes_per_chunk']/1024:.0f}KB max_err={mm['max_abs_err']:.2e}", flush=True)
        except Exception as e:
            print(f"  ring={cfg['ring_dim']} FAILED: {e}", flush=True)

    scale_bench = []
    for nc in [2, 4, 6, 8, 10, 12]:
        u = rng.normal(0.0, 0.05, size=(nc, vec_len))
        w = np.ones(nc) / float(nc)
        _, mm = run_openfhe_aggregation(u, w, mode="multiparty", ring_dim=16384, scale_mod=50, first_mod=60, mult_depth=1)
        _, ms = run_openfhe_aggregation(u, w, mode="single", ring_dim=16384, scale_mod=50, first_mod=60, mult_depth=1)
        _, ma = run_secagg_pairwise_masking(u, w, seed=42)
        scale_bench.append({"n_clients": nc, "multiparty": mm, "single": ms, "secagg": ma})
        print(f"  Scale N={nc:2d}: MK-CKKS={mm['total_round_ms']:6.1f}ms ({mm['total_ct_bytes_sent']/1e6:5.1f}MB) | Single={ms['total_round_ms']:5.1f}ms | SecAgg={ma['total_round_ms']:5.1f}ms", flush=True)
    save_json("crypto_benchmarks.json", {"parameter_sweep": param_bench, "client_scalability": scale_bench})

    # [6] Privacy Attacks (MIA + Update Exposure)
    print("\n=== [6/7] Privacy Attack Evaluation ===", flush=True)
    mem_idx = rng.choice(len(X_tr), size=5000, replace=False)
    non_idx = rng.choice(len(X_te), size=5000, replace=False)

    def mia_score(pm, ym, pn, yn):
        eps = 1e-7
        lm = -(ym * np.log(np.clip(pm, eps, 1 - eps)) + (1 - ym) * np.log(np.clip(1 - pm, eps, 1 - eps)))
        ln = -(yn * np.log(np.clip(pn, eps, 1 - eps)) + (1 - yn) * np.log(np.clip(1 - pn, eps, 1 - eps)))
        scores = np.concatenate([-lm, -ln])
        labels = np.concatenate([np.ones(len(lm)), np.zeros(len(ln))])
        auc = float(roc_auc_score(labels, scores))
        thr = float(np.median(scores))
        return {"mia_auc": auc, "mia_adv": float(2.0 * abs(auc - 0.5)), "mia_bal_acc": float(np.mean((scores >= thr) == labels))}

    mia_res = {}
    # Centralised AR-FIN
    cm = build_arfin(input_dim=X_tr.shape[1])
    train_torch_cent(cm, X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=12, seed=42)
    mia_res["Centralised_AR-FIN"] = mia_score(predict_probs(cm, X_tr[mem_idx]), y_tr[mem_idx], predict_probs(cm, X_te[non_idx]), y_te[non_idx])
    print(f"  MIA Centralised_AR-FIN  : AUC={mia_res['Centralised_AR-FIN']['mia_auc']:.4f} Adv={mia_res['Centralised_AR-FIN']['mia_adv']:.4f}", flush=True)

    for label, method, sparse, adapt, sigma in [
        ("FedAvg_Plain", "fedavg", 1.0, False, 0.0),
        ("MK-FedSecure", "mk_fedsecure", 0.5, True, 0.0),
        ("MK-FedSecure_DP0.02", "mk_fedsecure", 0.5, True, 0.02),
        ("MK-FedSecure_DP0.05", "mk_fedsecure", 0.5, True, 0.05),
    ]:
        # Evaluate both non-member & member logits by passing X_eval = concat(X_te, X_tr[mem_idx])!
        X_eval_cat = np.vstack([X_te, X_tr[mem_idx]])
        y_eval_cat = np.concatenate([y_te, y_tr[mem_idx]])
        res = run_federated_experiment(
            X_tr, y_tr, p_non_iid, X_va, y_va, X_eval_cat, y_eval_cat,
            method=method, num_rounds=NUM_ROUNDS, local_epochs=LOCAL_EPOCHS, seed=42,
            sparse_block_ratio=sparse, use_adaptive_weights=adapt, use_he_in_loop=False, dp_noise_sigma=sigma,
        )
        p_non = res["test_probs"][:len(X_te)][non_idx]
        p_mem = res["test_probs"][len(X_te):]
        ms = mia_score(p_mem, y_tr[mem_idx], p_non, y_te[non_idx])
        ms["test_pr_auc"] = float(average_precision_score(y_te, res["test_probs"][:len(X_te)]))
        mia_res[label] = ms
        print(f"  MIA {label:20s}: AUC={ms['mia_auc']:.4f} Adv={ms['mia_adv']:.4f} PR-AUC={ms['test_pr_auc']:.4f}", flush=True)

    # Update exposure check
    u_batch = rng.normal(0.0, 0.05, size=(8, 25731))
    agg_mk, meta_mk = run_openfhe_aggregation(u_batch, np.ones(8) / 8.0, mode="multiparty", verify_wrong_key=True)
    cos_agg = float(np.dot(u_batch[0], agg_mk) / (np.linalg.norm(u_batch[0]) * np.linalg.norm(agg_mk) + 1e-12))
    save_json("privacy_attacks.json", {
        "mia": mia_res,
        "update_leakage": {
            "FedAvg_coordinator_raw_cos": 1.0,
            "MK_FedSecure_single_sk_decrypt_err": float(meta_mk["wrong_key_max_err"]),
            "MK_FedSecure_post_agg_client_cosine": cos_agg,
            "MK_FedSecure_coordinator_view": "Ciphertext only (no secret key share held)",
        },
    })

    # [7] Ablation Studies
    print("\n=== [7/7] Ablation Studies ===", flush=True)
    abl_configs = [
        ("A_Full_MK-FedSecure", dict(variant="full", use_adaptive_weights=True, sparse_block_ratio=0.5, proximal_mu=0.01, use_he_in_loop=True, dp_noise_sigma=0.0)),
        ("B_No_Block_Scheduling", dict(variant="full", use_adaptive_weights=True, sparse_block_ratio=1.0, proximal_mu=0.01, use_he_in_loop=True, dp_noise_sigma=0.0)),
        ("C_No_Adaptive_Weights", dict(variant="full", use_adaptive_weights=False, sparse_block_ratio=0.5, proximal_mu=0.01, use_he_in_loop=True, dp_noise_sigma=0.0)),
        ("D_No_Proximal_Term", dict(variant="full", use_adaptive_weights=True, sparse_block_ratio=0.5, proximal_mu=0.0, use_he_in_loop=True, dp_noise_sigma=0.0)),
        ("E_No_Residual_Blocks", dict(variant="no_residual", use_adaptive_weights=True, sparse_block_ratio=0.5, proximal_mu=0.01, use_he_in_loop=True, dp_noise_sigma=0.0)),
        ("F_No_Attention_SE", dict(variant="no_attention", use_adaptive_weights=True, sparse_block_ratio=0.5, proximal_mu=0.01, use_he_in_loop=True, dp_noise_sigma=0.0)),
        ("G_No_Anomaly_Branch", dict(variant="no_anomaly", use_adaptive_weights=True, sparse_block_ratio=0.5, proximal_mu=0.01, use_he_in_loop=True, dp_noise_sigma=0.0)),
        ("H_With_DP_sigma0.02", dict(variant="full", use_adaptive_weights=True, sparse_block_ratio=0.5, proximal_mu=0.01, use_he_in_loop=True, dp_noise_sigma=0.02)),
    ]
    abl_res = {}
    for label, kw in abl_configs:
        res = run_federated_experiment(
            X_tr, y_tr, p_non_iid, X_va, y_va, X_te, y_te,
            method="mk_fedsecure", num_rounds=NUM_ROUNDS, local_epochs=LOCAL_EPOCHS, seed=42, **kw,
        )
        abl_res[label] = {
            **res["test_metrics"],
            "n_params": res["n_params"],
            "total_comm_mb": res["total_comm_mb"],
            "total_he_sec": res["total_he_sec"],
        }
        print(f"  {label:24s}: PR-AUC={res['test_metrics']['pr_auc']:.4f} F1={res['test_metrics']['fraud_f1']:.4f} Comm={res['total_comm_mb']:5.1f}MB HE={res['total_he_sec']:4.2f}s", flush=True)
    save_json("ablation_results.json", abl_res)

    # Statistical validation
    stat_out = {"paired_bootstrap": {}, "friedman_fl": {}, "wilcoxon": {}}
    mk_p = fl_probs["MK-FedSecure"]
    for ref_name, ref_p in [
        ("FedAvg", fl_probs["FedAvg"]),
        ("FedProx", fl_probs["FedProx"]),
        ("Threshold-MK-CKKS", fl_probs["Threshold-MK-CKKS"]),
        ("Centralised_AR-FIN", cent_probs["Centralised_AR-FIN"]),
    ]:
        stat_out["paired_bootstrap"][f"MK-FedSecure_vs_{ref_name}_pr_auc"] = paired_bootstrap_ci(y_te, mk_p, ref_p, average_precision_score, 1000, 42)
        stat_out["paired_bootstrap"][f"MK-FedSecure_vs_{ref_name}_roc_auc"] = paired_bootstrap_ci(y_te, mk_p, ref_p, roc_auc_score, 1000, 42)

    methods = list(fl_res.keys())
    matrix = [[r["pr_auc"] for r in fl_res[m]] for m in methods]
    fs, fp = stats.friedmanchisquare(*matrix)
    stat_out["friedman_fl"] = {"methods": methods, "statistic": float(fs), "p_value": float(fp), "n_seeds": len(SEEDS)}
    a = np.array([r["pr_auc"] for r in fl_res["MK-FedSecure"]])
    b = np.array([r["pr_auc"] for r in fl_res["FedAvg"]])
    try:
        ws, wp = stats.wilcoxon(a, b)
        stat_out["wilcoxon"]["MK-FedSecure_vs_FedAvg_pr_auc"] = {"statistic": float(ws), "p_value": float(wp)}
    except Exception as e:
        stat_out["wilcoxon"]["MK-FedSecure_vs_FedAvg_pr_auc"] = {"error": str(e)}
    with open(STATS_DIR / "statistical_tests.json", "w") as f:
        json.dump(stat_out, f, indent=2)

    # Save test predictions & summary CSV
    np.savez_compressed(
        METRICS_DIR / "test_predictions.npz",
        y_test=y_te,
        **{f"cent_{k}": v for k, v in cent_probs.items()},
        **{f"fl_{k}": v for k, v in fl_probs.items()},
    )
    def summ(runs, name, cat):
        row = {"Method": name, "Category": cat}
        for k in ["pr_auc", "roc_auc", "fraud_f1", "macro_f1", "precision", "recall", "mcc", "accuracy"]:
            vs = [r[k] for r in runs]
            row[f"{k}_mean"] = float(np.mean(vs)); row[f"{k}_std"] = float(np.std(vs))
        row["comm_mb"] = float(np.mean([r["total_comm_mb"] for r in runs])) if "total_comm_mb" in runs[0] else 0.0
        row["he_sec"] = float(np.mean([r["total_he_sec"] for r in runs])) if "total_he_sec" in runs[0] else 0.0
        return row
    rows = [summ(v, k, "Centralised") for k, v in cent_res.items()] + [summ(v, k, "Federated") for k, v in fl_res.items()]
    pd.DataFrame(rows).to_csv(TABLES_DIR / "benchmark_summary.csv", index=False)

    print(f"\nALL 7 SECTIONS COMPLETE in {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
