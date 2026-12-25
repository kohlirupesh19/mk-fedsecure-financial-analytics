"""Dataset integrity & leakage-prevention tests."""

from pathlib import Path
import numpy as np


def test_dataset_splits_and_no_overlap():
    root = Path(__file__).resolve().parents[1]
    data = np.load(root / "data" / "processed" / "creditcard_180k_splits.npz", allow_pickle=True)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]

    assert len(X_tr) + len(X_va) + len(X_te) == 180_000
    assert X_tr.shape[1] == 33
    assert np.isfinite(X_tr).all() and np.isfinite(X_va).all() and np.isfinite(X_te).all()
    assert y_tr.sum() > 0 and y_va.sum() > 0 and y_te.sum() > 0
    # Strict temporal ordering: max(train time) <= min(val time) <= min(test time)
    assert data["t_train_range"][1] <= data["t_val_range"][0]
    assert data["t_val_range"][1] <= data["t_test_range"][0]


def test_partitions_cover_all_training_indices():
    root = Path(__file__).resolve().parents[1]
    data = np.load(root / "data" / "processed" / "creditcard_180k_splits.npz", allow_pickle=True)
    n_train = len(data["y_train"])
    for fname in ["iid_n8.npz", "non_iid_a05_n8.npz", "non_iid_a02_n8.npz"]:
        p = np.load(root / "data" / "partitions" / fname)
        all_idx = np.concatenate([p[k] for k in p.files])
        assert len(all_idx) == n_train
        assert len(np.unique(all_idx)) == n_train
