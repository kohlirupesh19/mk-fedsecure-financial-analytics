"""Prepare and partition the ULB European Credit Card Fraud Detection dataset.

Source: OpenML ID 1597 (Dal Pozzolo et al., 2015/2018), public license.
Steps:
  1. Load raw ARFF (284,807 transactions, 30 features + Class).
  2. Remove exact duplicate rows (1,081 duplicates -> 283,726 unique records)
     to prevent train-validation-test leakage.
  3. Draw a deterministic stratified sample of 180,000 unique transactions
     preserving the exact fraud prevalence (~0.1667%).
  4. Sort by Time and apply a strict temporal 70/15/15 train/val/test split.
  5. Engineer 3 leakage-free stateless features:
       - log_Amount = log1p(max(Amount, 0))
       - hour_sin = sin(2*pi*(Time mod 86400)/86400)
       - hour_cos = cos(2*pi*(Time mod 86400)/86400)
     Standardization (StandardScaler) is fit ONLY on the training split.
  6. Generate IID and Non-IID (Dirichlet alpha=0.5, alpha=0.2) federated
     partitions across N=8 simulated financial institutions, plus scalability
     partitions for N in {4, 6, 8, 10, 12}.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

SEED = 42
TARGET_TOTAL = 180_000
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
DEFAULT_CLIENTS = 8


def load_and_clean(raw_path: str) -> tuple[pd.DataFrame, dict]:
    data, _ = arff.loadarff(raw_path)
    df = pd.DataFrame(data)
    df["Class"] = df["Class"].apply(
        lambda x: int(x.decode()) if isinstance(x, (bytes, bytearray)) else int(x)
    )
    stats = {
        "original_rows": int(len(df)),
        "original_frauds": int(df["Class"].sum()),
        "original_fraud_rate": float(df["Class"].mean()),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows_removed": int(df.duplicated().sum()),
    }
    df = df.drop_duplicates().reset_index(drop=True)
    stats["dedup_rows"] = int(len(df))
    stats["dedup_frauds"] = int(df["Class"].sum())
    stats["dedup_fraud_rate"] = float(df["Class"].mean())
    return df, stats


def stratified_subset(df: pd.DataFrame, n_target: int, seed: int) -> pd.DataFrame:
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_target, random_state=seed)
    idx, _ = next(sss.split(df, df["Class"]))
    sub = df.iloc[idx].copy()
    sub = sub.sort_values("Time", kind="mergesort").reset_index(drop=True)
    return sub


def add_features(df: pd.DataFrame) -> tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    out["log_Amount"] = np.log1p(np.clip(out["Amount"].values, 0.0, None))
    tod = np.mod(out["Time"].values, 86400.0) / 86400.0
    out["hour_sin"] = np.sin(2.0 * np.pi * tod)
    out["hour_cos"] = np.cos(2.0 * np.pi * tod)
    feature_cols = (
        ["Time"]
        + [f"V{i}" for i in range(1, 29)]
        + ["Amount", "log_Amount", "hour_sin", "hour_cos"]
    )
    return out, feature_cols


def make_iid_partitions(y: np.ndarray, n_clients: int, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    pos_splits = np.array_split(pos_idx, n_clients)
    neg_splits = np.array_split(neg_idx, n_clients)
    parts: Dict[str, np.ndarray] = {}
    for i in range(n_clients):
        idxs = np.concatenate([pos_splits[i], neg_splits[i]])
        rng.shuffle(idxs)
        parts[f"client_{i}"] = idxs.astype(np.int64)
    return parts


def make_non_iid_dirichlet_partitions(
    X: np.ndarray,
    y: np.ndarray,
    n_clients: int,
    alpha: float,
    seed: int,
    min_samples: int = 3000,
) -> Dict[str, np.ndarray]:
    """Non-IID partitioning combining:
      - Dirichlet label/volume skew across fraud and legitimate classes.
      - Mild behavioural clustering along transaction log-amount & time so
        institutions genuinely reflect distinct customer/volume profiles.
    """
    rng = np.random.default_rng(seed)
    n_total = len(y)

    # Ensure every client gets at least min_samples total and at least 2 fraud
    # cases so local PR-AUC and fraud training remain well-defined.
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    # Sort negative pool by a noisy projection of log_Amount (col 30) & V1 (col 1)
    # to create genuine covariate shift across institutions.
    score_neg = 0.6 * X[neg_idx, 30] + 0.4 * X[neg_idx, 1] + rng.normal(0, 0.9, size=len(neg_idx))
    neg_idx = neg_idx[np.argsort(score_neg)]

    # Draw Dirichlet proportions for fraud prevalence skew
    p_pos = rng.dirichlet(np.full(n_clients, alpha))
    p_neg = rng.dirichlet(np.full(n_clients, max(alpha * 2.5, 0.8)))

    # Floor counts safely
    pos_min = 2 if len(pos_idx) >= 2 * n_clients else 1
    pos_rem = len(pos_idx) - pos_min * n_clients
    pos_counts = pos_min + rng.multinomial(pos_rem, p_pos)

    neg_min = min(min_samples, len(neg_idx) // (2 * n_clients))
    neg_rem = len(neg_idx) - neg_min * n_clients
    neg_counts = neg_min + rng.multinomial(neg_rem, p_neg)

    parts: Dict[str, np.ndarray] = {}
    p_ptr = 0
    n_ptr = 0
    for i in range(n_clients):
        pi = pos_idx[p_ptr : p_ptr + pos_counts[i]]
        ni = neg_idx[n_ptr : n_ptr + neg_counts[i]]
        p_ptr += pos_counts[i]
        n_ptr += neg_counts[i]
        idxs = np.concatenate([pi, ni])
        rng.shuffle(idxs)
        parts[f"client_{i}"] = idxs.astype(np.int64)

    assert sum(len(v) for v in parts.values()) == n_total
    return parts


def summarize_partitions(y: np.ndarray, parts: Dict[str, np.ndarray]) -> list[dict]:
    summary = []
    for k, idxs in parts.items():
        yk = y[idxs]
        summary.append(
            {
                "client": k,
                "n_samples": int(len(idxs)),
                "n_fraud": int(yk.sum()),
                "fraud_rate": float(yk.mean()),
            }
        )
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    raw_path = root / "data" / "raw" / "creditcard_openml_1597.arff"
    proc_dir = root / "data" / "processed"
    part_dir = root / "data" / "partitions"
    proc_dir.mkdir(parents=True, exist_ok=True)
    part_dir.mkdir(parents=True, exist_ok=True)

    df, stats = load_and_clean(str(raw_path))
    sub = stratified_subset(df, TARGET_TOTAL, SEED)
    sub, feature_cols = add_features(sub)

    n = len(sub)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    train_df = sub.iloc[:n_train].copy()
    val_df = sub.iloc[n_train : n_train + n_val].copy()
    test_df = sub.iloc[n_train + n_val :].copy()

    # Fit scaler strictly on training split
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].values).astype(np.float32)
    X_val = scaler.transform(val_df[feature_cols].values).astype(np.float32)
    X_test = scaler.transform(test_df[feature_cols].values).astype(np.float32)

    y_train = train_df["Class"].values.astype(np.int64)
    y_val = val_df["Class"].values.astype(np.int64)
    y_test = test_df["Class"].values.astype(np.int64)

    # Save processed dataset splits
    np.savez_compressed(
        proc_dir / "creditcard_180k_splits.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=np.array(feature_cols),
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
        t_train_range=np.array([train_df["Time"].min(), train_df["Time"].max()]),
        t_val_range=np.array([val_df["Time"].min(), val_df["Time"].max()]),
        t_test_range=np.array([test_df["Time"].min(), test_df["Time"].max()]),
    )

    # Build partitions for N=8 (IID, non-IID alpha=0.5, severe non-IID alpha=0.2)
    iid_8 = make_iid_partitions(y_train, DEFAULT_CLIENTS, SEED)
    non_iid_8_05 = make_non_iid_dirichlet_partitions(X_train, y_train, DEFAULT_CLIENTS, 0.5, SEED)
    non_iid_8_02 = make_non_iid_dirichlet_partitions(X_train, y_train, DEFAULT_CLIENTS, 0.2, SEED + 1)

    np.savez_compressed(part_dir / "iid_n8.npz", **iid_8)
    np.savez_compressed(part_dir / "non_iid_a05_n8.npz", **non_iid_8_05)
    np.savez_compressed(part_dir / "non_iid_a02_n8.npz", **non_iid_8_02)

    # Scalability partitions for N in {4, 6, 8, 10, 12}
    scalability_summaries = {}
    for nc in [4, 6, 8, 10, 12]:
        p = make_non_iid_dirichlet_partitions(X_train, y_train, nc, 0.5, SEED + nc)
        np.savez_compressed(part_dir / f"non_iid_a05_n{nc}.npz", **p)
        scalability_summaries[str(nc)] = summarize_partitions(y_train, p)

    # Save metadata summary JSON
    summary = {
        "dataset_name": "ULB European Credit Card Fraud Detection",
        "source": "OpenML ID 1597",
        "source_url": "https://www.openml.org/data/v1/download/1673544/creditcard.arff",
        "license": "Public (ODbL / OpenML Public)",
        "cleaning": stats,
        "selected_subset": {
            "total_rows": int(n),
            "total_frauds": int(sub["Class"].sum()),
            "fraud_rate": float(sub["Class"].mean()),
            "num_features": len(feature_cols),
            "feature_names": feature_cols,
        },
        "splits": {
            "train": {
                "rows": int(len(y_train)),
                "frauds": int(y_train.sum()),
                "fraud_rate": float(y_train.mean()),
                "time_min": float(train_df["Time"].min()),
                "time_max": float(train_df["Time"].max()),
            },
            "val": {
                "rows": int(len(y_val)),
                "frauds": int(y_val.sum()),
                "fraud_rate": float(y_val.mean()),
                "time_min": float(val_df["Time"].min()),
                "time_max": float(val_df["Time"].max()),
            },
            "test": {
                "rows": int(len(y_test)),
                "frauds": int(y_test.sum()),
                "fraud_rate": float(y_test.mean()),
                "time_min": float(test_df["Time"].min()),
                "time_max": float(test_df["Time"].max()),
            },
        },
        "partitions": {
            "iid_n8": summarize_partitions(y_train, iid_8),
            "non_iid_a05_n8": summarize_partitions(y_train, non_iid_8_05),
            "non_iid_a02_n8": summarize_partitions(y_train, non_iid_8_02),
            "scalability_non_iid_a05": scalability_summaries,
        },
    }
    with open(root / "data" / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Prepared 180,000-row dataset successfully!")
    print(f"  Train: {len(y_train)} rows, {y_train.sum()} frauds ({y_train.mean()*100:.4f}%)")
    print(f"  Val:   {len(y_val)} rows, {y_val.sum()} frauds ({y_val.mean()*100:.4f}%)")
    print(f"  Test:  {len(y_test)} rows, {y_test.sum()} frauds ({y_test.mean()*100:.4f}%)")
    print("  Non-IID (alpha=0.5, N=8) clients:")
    for row in summary["partitions"]["non_iid_a05_n8"]:
        print(
            f"    {row['client']}: n={row['n_samples']:5d}, "
            f"frauds={row['n_fraud']:3d} ({row['fraud_rate']*100:.3f}%)"
        )


if __name__ == "__main__":
    main()
