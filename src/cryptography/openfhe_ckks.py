"""Python interface to the native OpenFHE Threshold Multiparty CKKS engine.

Also provides a TenSEAL single-key CKKS cross-verification helper and
a secure pairwise-masking aggregation (SecAgg) simulation baseline.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

ENGINE_PATH = Path(__file__).resolve().parents[1] / "cpp" / "mkhe_ckks_engine"


def run_openfhe_aggregation(
    updates: np.ndarray,
    weights: np.ndarray,
    mode: str = "multiparty",
    ring_dim: int = 16384,
    scale_mod: int = 50,
    first_mod: int = 60,
    mult_depth: int = 1,
    verify_wrong_key: bool = False,
) -> Tuple[np.ndarray, Dict]:
    """Execute genuine OpenFHE CKKS homomorphic weighted aggregation.

    Parameters
    ----------
    updates : np.ndarray of shape [n_clients, vec_len]
        Plaintext model update vectors held locally by each institution.
    weights : np.ndarray of shape [n_clients]
        Aggregation weights summing to 1.0.
    mode : {"single", "multiparty"}
        - "single": OpenFHE single-key CKKS (trusted dealer holds sk).
        - "multiparty": OpenFHE Threshold Multiparty CKKS under
          NOISE_FLOODING_MULTIPARTY (independent secret key shares per
          institution, interactive MultipartyKeyGen, MultipartyDecryptLead /
          Main / Fusion; no single party can decrypt).
    """
    assert mode in ("single", "multiparty")
    updates64 = np.ascontiguousarray(updates, dtype=np.float64)
    weights64 = np.ascontiguousarray(weights, dtype=np.float64)
    weights64 = weights64 / np.sum(weights64)
    n_clients, vec_len = updates64.shape

    if not ENGINE_PATH.exists():
        raise FileNotFoundError(
            f"OpenFHE engine binary not found at {ENGINE_PATH}. "
            "Build src/cpp/CMakeLists.txt first."
        )

    with tempfile.TemporaryDirectory(prefix="mkhe_") as tmpdir:
        up_path = Path(tmpdir) / "updates.bin"
        wt_path = Path(tmpdir) / "weights.bin"
        out_path = Path(tmpdir) / "out.bin"
        updates64.tofile(up_path)
        weights64.tofile(wt_path)

        cmd = [
            str(ENGINE_PATH),
            mode,
            str(n_clients),
            str(vec_len),
            str(ring_dim),
            str(scale_mod),
            str(first_mod),
            str(mult_depth),
            str(up_path),
            str(wt_path),
            str(out_path),
            "1" if verify_wrong_key else "0",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        meta = json.loads(res.stdout.strip().splitlines()[-1])
        agg = np.fromfile(out_path, dtype=np.float64)
        return agg, meta


def run_secagg_pairwise_masking(
    updates: np.ndarray,
    weights: np.ndarray,
    seed: int = 42,
    scale: float = 1e6,
) -> Tuple[np.ndarray, Dict]:
    """Fixed-point pairwise-masking Secure Aggregation baseline (Bonawitz et al., 2017).

    Each pair (i < j) derives a shared PRG mask r_{i,j} that cancels exactly
    at the coordinator when summed over all participating clients:
      masked_i = round(w_i * u_i * scale) + sum_{j>i} r_{i,j} - sum_{j<i} r_{j,i}
    Coordinator recovers exact fixed-point sum without viewing individual u_i.
    """
    import time

    t0 = time.perf_counter()
    u = np.asarray(updates, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    n_clients, vec_len = u.shape
    rng = np.random.default_rng(seed)

    # Fixed-point integer encoding (mod 2^62 simulated via int64)
    masked = np.round(u * w[:, None] * scale).astype(np.int64)
    t_mask = 0.0
    for i in range(n_clients):
        for j in range(i + 1, n_clients):
            tm0 = time.perf_counter()
            r = rng.integers(-10_000_000, 10_000_000, size=vec_len, dtype=np.int64)
            masked[i] += r
            masked[j] -= r
            t_mask += (time.perf_counter() - tm0) * 1000.0

    te0 = time.perf_counter()
    agg_int = masked.sum(axis=0)
    agg = agg_int.astype(np.float64) / scale
    eval_ms = (time.perf_counter() - te0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    ref = (u * w[:, None]).sum(axis=0)
    diff = np.abs(ref - agg)
    meta = {
        "mode": "secagg_pairwise_mask",
        "n_clients": int(n_clients),
        "vec_len": int(vec_len),
        "mask_ms": float(t_mask),
        "eval_ms": float(eval_ms),
        "total_round_ms": float(total_ms),
        "total_bytes_sent": int(n_clients * vec_len * 8),  # int64 masked shares
        "max_abs_err": float(diff.max()),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "rel_l2_err": float(np.linalg.norm(diff) / max(np.linalg.norm(ref), 1e-12)),
    }
    return agg, meta
