"""Cryptographic correctness & security tests for OpenFHE Threshold Multiparty CKKS."""

import numpy as np
import pytest

from src.cryptography.openfhe_ckks import (
    run_openfhe_aggregation,
    run_secagg_pairwise_masking,
)


def test_single_key_ckks_correctness():
    rng = np.random.default_rng(7)
    u = rng.normal(0.0, 0.05, size=(4, 10000))
    w = np.array([0.1, 0.2, 0.3, 0.4])
    ref = (u * w[:, None]).sum(axis=0)
    agg, meta = run_openfhe_aggregation(u, w, mode="single", ring_dim=16384)
    assert meta["security_level"] == "HEStd_128_classic"
    assert meta["n_chunks"] == 2
    assert np.max(np.abs(ref - agg)) < 1e-6


def test_threshold_multiparty_ckks_correctness_and_wrong_key_failure():
    rng = np.random.default_rng(11)
    u = rng.normal(0.0, 0.05, size=(5, 9000))
    w = np.array([0.15, 0.25, 0.20, 0.10, 0.30])
    ref = (u * w[:, None]).sum(axis=0)
    agg, meta = run_openfhe_aggregation(
        u, w, mode="multiparty", ring_dim=16384, verify_wrong_key=True
    )
    assert meta["security_level"] == "HEStd_128_classic"
    assert np.max(np.abs(ref - agg)) < 1e-5
    # Single unauthorized secret key share MUST fail to decrypt accurately
    assert meta["wrong_key_max_err"] > 1e-1


def test_secagg_pairwise_masking_correctness():
    rng = np.random.default_rng(19)
    u = rng.normal(0.0, 0.05, size=(6, 4000))
    w = np.ones(6) / 6.0
    ref = (u * w[:, None]).sum(axis=0)
    agg, meta = run_secagg_pairwise_masking(u, w, seed=19)
    assert np.max(np.abs(ref - agg)) < 1e-5
