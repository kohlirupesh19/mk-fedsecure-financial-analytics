"""Federated Learning engine supporting:
  - Local-only training per institution
  - Centralised upper-bound reference training
  - FedAvg (McMahan et al., 2017)
  - FedProx (Li et al., 2020)
  - SCAFFOLD (Karimireddy et al., 2020)
  - SecAgg (Bonawitz et al., 2017 pairwise masking)
  - Single-Key CKKS (OpenFHE)
  - Threshold Multiparty CKKS (OpenFHE MultipartyKeyGen + DecryptLead/Main/Fusion)
  - Proposed MK-FedSecure: Adaptive Block-Scheduled Threshold Multiparty CKKS
    with drift-aware weighted aggregation, norm clipping, proximal regularization,
    and error-feedback residual accumulation.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.cryptography.openfhe_ckks import (
    run_openfhe_aggregation,
    run_secagg_pairwise_masking,
)
from src.evaluation.metrics import compute_classification_metrics, find_best_threshold
from src.models.ar_fin import (
    ARFIN,
    binary_focal_loss,
    get_flat_params,
    set_flat_params,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int = 1024, shuffle: bool = True) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(X.astype(np.float32)),
        torch.from_numpy(y.astype(np.float32)),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def predict_probs(model: torch.nn.Module, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size].astype(np.float32))
            logits, _ = model(xb)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def train_local_epochs(
    model: torch.nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 1024,
    pos_weight: float = 10.0,
    focal_gamma: float = 2.0,
    anomaly_weight: float = 0.1,
    proximal_mu: float = 0.0,
    global_params: Optional[torch.Tensor] = None,
    control_diff: Optional[torch.Tensor] = None,
) -> float:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = make_loader(X, y, batch_size=batch_size, shuffle=True)

    # Bound pos_weight safely so single-fraud clients stay numerically stable
    pw = float(np.clip(pos_weight, 1.0, 25.0))
    total_loss = 0.0
    n_steps = 0

    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            logits, recon_err = model(xb)
            loss = binary_focal_loss(logits, yb, pos_weight=pw, gamma=focal_gamma)
            if recon_err is not None and anomaly_weight > 0.0:
                loss = loss + anomaly_weight * recon_err.mean()
            if proximal_mu > 0.0 and global_params is not None:
                prox = 0.0
                offset = 0
                for p in model.parameters():
                    n = p.numel()
                    gp = global_params[offset : offset + n].view_as(p).to(p.dtype)
                    prox = prox + torch.sum((p - gp) ** 2)
                    offset += n
                loss = loss + 0.5 * proximal_mu * prox
            loss.backward()
            if control_diff is not None:
                offset = 0
                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:
                            n = p.numel()
                            p.grad.add_(control_diff[offset : offset + n].view_as(p).to(p.dtype))
                        offset += p.numel()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_steps += 1
    return total_loss / max(n_steps, 1)


def build_arfin(input_dim: int = 33, variant: str = "full", d_model: int = 64) -> ARFIN:
    if variant == "full":
        return ARFIN(input_dim=input_dim, d_model=d_model, use_residual=True, use_attention=True, use_anomaly_branch=True)
    elif variant == "no_residual":
        return ARFIN(input_dim=input_dim, d_model=d_model, use_residual=False, use_attention=True, use_anomaly_branch=True)
    elif variant == "no_attention":
        return ARFIN(input_dim=input_dim, d_model=d_model, use_residual=True, use_attention=False, use_anomaly_branch=True)
    elif variant == "no_anomaly":
        return ARFIN(input_dim=input_dim, d_model=d_model, use_residual=True, use_attention=True, use_anomaly_branch=False)
    else:
        raise ValueError(f"Unknown AR-FIN variant: {variant}")


def clip_update(delta: np.ndarray, clip_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(delta))
    if norm > clip_norm and norm > 1e-12:
        return delta * (clip_norm / norm)
    return delta


def compute_adaptive_client_weights(
    client_sizes: np.ndarray,
    client_losses: np.ndarray,
    client_frauds: np.ndarray,
    mode: str = "fedavg",
) -> np.ndarray:
    if mode == "fedavg":
        w = client_sizes.astype(np.float64)
    else:
        # MK-FedSecure drift- & prevalence-aware bounded weighting:
        # Smooths extreme class-imbalance skew while respecting sample volume.
        size_term = np.sqrt(client_sizes.astype(np.float64))
        fraud_term = np.log1p(client_frauds.astype(np.float64)) + 1.0
        loss_term = 1.0 / np.clip(client_losses.astype(np.float64), 0.15, 5.0)
        w = size_term * (0.65 + 0.35 * (fraud_term / np.mean(fraud_term))) * (0.7 + 0.3 * (loss_term / np.mean(loss_term)))
    return w / np.sum(w)


def run_federated_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    partitions: Dict[str, np.ndarray],
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    method: str = "mk_fedsecure",
    num_rounds: int = 20,
    local_epochs: int = 2,
    lr: float = 1.2e-3,
    seed: int = 42,
    dropout_rate: float = 0.0,
    variant: str = "full",
    ring_dim: int = 16384,
    scale_mod: int = 50,
    first_mod: int = 60,
    clip_norm: float = 5.0,
    proximal_mu: float = 0.01,
    sparse_block_ratio: float = 1.0,
    use_adaptive_weights: bool = True,
    use_he_in_loop: bool = False,
    dp_noise_sigma: float = 0.0,
    he_chunk_size: int = 8192,
) -> Dict:
    """Execute one complete federated learning simulation run.

    When `use_he_in_loop=True`, every selected active block of every round is
    genuinely encrypted, homomorphically aggregated, and decrypted via OpenFHE
    (`single` or `multiparty` Threshold CKKS).
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    client_keys = sorted(partitions.keys())
    n_clients = len(client_keys)

    global_model = build_arfin(input_dim=X_train.shape[1], variant=variant)
    w_global = get_flat_params(global_model).numpy()
    p_dim = len(w_global)

    # For SCAFFOLD control variates
    c_global = np.zeros(p_dim, dtype=np.float64)
    c_locals = [np.zeros(p_dim, dtype=np.float64) for _ in range(n_clients)]

    # For MK-FedSecure residual error feedback (block-wise sparsification)
    residuals = [np.zeros(p_dim, dtype=np.float64) for _ in range(n_clients)]
    n_blocks = (p_dim + he_chunk_size - 1) // he_chunk_size

    # Client statistics (pre-computed locally)
    sizes = np.array([len(partitions[k]) for k in client_keys], dtype=np.float64)
    frauds = np.array([y_train[partitions[k]].sum() for k in client_keys], dtype=np.float64)

    # Global class imbalance weight computed cleanly (using standard median/smoothed ratio)
    global_pos_weight = float(np.clip((len(y_train) - y_train.sum()) / max(y_train.sum(), 1) * 0.05, 4.0, 20.0))

    history = {
        "round": [],
        "val_pr_auc": [],
        "val_roc_auc": [],
        "val_f1": [],
        "comm_bytes_round": [],
        "he_time_ms_round": [],
        "max_approx_err": [],
        "n_active_clients": [],
    }
    total_comm_bytes = 0
    total_he_ms = 0.0
    total_train_sec = 0.0
    t_start = time.perf_counter()

    for r in range(1, num_rounds + 1):
        # Simulate client dropout if requested
        if dropout_rate > 0.0:
            keep = rng.random(n_clients) >= dropout_rate
            if keep.sum() < 2:
                keep[rng.choice(n_clients, size=2, replace=False)] = True
            active_idx = np.where(keep)[0]
        else:
            active_idx = np.arange(n_clients)

        local_deltas = []
        local_losses = []

        for ci in active_idx:
            idxs = partitions[client_keys[ci]]
            Xc, yc = X_train[idxs], y_train[idxs]
            local_model = build_arfin(input_dim=X_train.shape[1], variant=variant)
            set_flat_params(local_model, torch.from_numpy(w_global))

            mu = proximal_mu if method in ("fedprox", "mk_fedsecure") else 0.0
            cdiff = torch.from_numpy(c_global - c_locals[ci]) if method == "scaffold" else None
            g_ref = torch.from_numpy(w_global) if mu > 0.0 else None

            loss_c = train_local_epochs(
                local_model,
                Xc,
                yc,
                epochs=local_epochs,
                lr=lr,
                pos_weight=global_pos_weight,
                proximal_mu=mu,
                global_params=g_ref,
                control_diff=cdiff,
            )
            w_local = get_flat_params(local_model).numpy()
            delta = w_local - w_global

            if method == "scaffold":
                steps = max(local_epochs * (len(Xc) // 1024 + 1), 1)
                c_new = c_locals[ci] - c_global + (w_global - w_local) / (steps * lr)
                c_global = c_global + (c_new - c_locals[ci]) / n_clients
                c_locals[ci] = c_new

            if method in ("mk_fedsecure", "single_key_he", "multi_key_he", "secagg"):
                delta = clip_update(delta, clip_norm=clip_norm)

            if dp_noise_sigma > 0.0:
                delta = delta + rng.normal(0.0, dp_noise_sigma * clip_norm / np.sqrt(len(active_idx)), size=p_dim)

            local_deltas.append(delta)
            local_losses.append(loss_c)

        updates_mat = np.stack(local_deltas, axis=0)
        losses_arr = np.array(local_losses, dtype=np.float64)
        agg_mode = "adaptive" if (method == "mk_fedsecure" and use_adaptive_weights) else "fedavg"
        agg_weights = compute_adaptive_client_weights(
            sizes[active_idx], losses_arr, frauds[active_idx], mode=agg_mode
        )

        # Determine active ciphertext blocks (MK-FedSecure adaptive block scheduling)
        if method == "mk_fedsecure" and sparse_block_ratio < 0.999 and r > 3:
            # Add residual error feedback before measuring block importance
            for k_idx, ci in enumerate(active_idx):
                updates_mat[k_idx] += residuals[ci]
            n_keep_blocks = max(1, int(np.ceil(n_blocks * sparse_block_ratio)))
            # Rotate deterministically + magnitude bias without revealing individual data
            # Use round-robin + warm-up schedule (completely data-independent for privacy!)
            start_b = ((r - 4) * n_keep_blocks) % n_blocks
            active_blocks = [(start_b + b) % n_blocks for b in range(n_keep_blocks)]
            mask = np.zeros(p_dim, dtype=bool)
            for b in active_blocks:
                mask[b * he_chunk_size : min((b + 1) * he_chunk_size, p_dim)] = True
            for k_idx, ci in enumerate(active_idx):
                residuals[ci] = np.where(mask, 0.0, updates_mat[k_idx])
            send_indices = np.where(mask)[0]
            updates_send = updates_mat[:, send_indices]
        else:
            active_blocks = list(range(n_blocks))
            send_indices = None
            updates_send = updates_mat

        # Aggregation protocol (genuine cryptography when use_he_in_loop=True)
        he_ms_round = 0.0
        comm_round = 0
        max_err = 0.0

        if method in ("multi_key_he", "mk_fedsecure") and use_he_in_loop:
            agg_sub, meta = run_openfhe_aggregation(
                updates_send,
                agg_weights,
                mode="multiparty",
                ring_dim=ring_dim,
                scale_mod=scale_mod,
                first_mod=first_mod,
                mult_depth=1,
            )
            he_ms_round = float(meta["total_round_ms"])
            comm_round = int(meta["total_ct_bytes_sent"])
            max_err = float(meta["max_abs_err"])
        elif method == "single_key_he" and use_he_in_loop:
            agg_sub, meta = run_openfhe_aggregation(
                updates_send,
                agg_weights,
                mode="single",
                ring_dim=ring_dim,
                scale_mod=scale_mod,
                first_mod=first_mod,
                mult_depth=1,
            )
            he_ms_round = float(meta["total_round_ms"])
            comm_round = int(meta["total_ct_bytes_sent"])
            max_err = float(meta["max_abs_err"])
        elif method == "secagg":
            agg_sub, meta = run_secagg_pairwise_masking(updates_send, agg_weights, seed=seed * 100 + r)
            he_ms_round = float(meta["total_round_ms"])
            comm_round = int(meta["total_bytes_sent"])
            max_err = float(meta["max_abs_err"])
        else:
            agg_sub = (updates_send * agg_weights[:, None]).sum(axis=0)
            # Plaintext float32 bytes sent by clients
            comm_round = int(len(active_idx) * updates_send.shape[1] * 4)

        if send_indices is not None:
            agg_full = np.zeros(p_dim, dtype=np.float64)
            agg_full[send_indices] = agg_sub
        else:
            agg_full = agg_sub

        w_global = w_global + agg_full
        set_flat_params(global_model, torch.from_numpy(w_global))

        total_comm_bytes += comm_round
        total_he_ms += he_ms_round

        # Evaluate on validation set
        val_probs = predict_probs(global_model, X_val)
        val_t = find_best_threshold(y_val, val_probs)
        val_m = compute_classification_metrics(y_val, val_probs, threshold=val_t)

        history["round"].append(r)
        history["val_pr_auc"].append(val_m["pr_auc"])
        history["val_roc_auc"].append(val_m["roc_auc"])
        history["val_f1"].append(val_m["fraud_f1"])
        history["comm_bytes_round"].append(comm_round)
        history["he_time_ms_round"].append(he_ms_round)
        history["max_approx_err"].append(max_err)
        history["n_active_clients"].append(int(len(active_idx)))

    total_train_sec = time.perf_counter() - t_start

    # Final evaluation on strictly held-out future test set (using val-tuned threshold!)
    val_probs = predict_probs(global_model, X_val)
    best_thresh = find_best_threshold(y_val, val_probs)
    test_probs = predict_probs(global_model, X_test)
    test_metrics = compute_classification_metrics(y_test, test_probs, threshold=best_thresh)

    return {
        "method": method,
        "seed": seed,
        "num_clients": n_clients,
        "num_rounds": num_rounds,
        "dropout_rate": dropout_rate,
        "variant": variant,
        "n_params": int(p_dim),
        "test_metrics": test_metrics,
        "total_comm_mb": float(total_comm_bytes / (1024 * 1024)),
        "total_he_sec": float(total_he_ms / 1000.0),
        "total_wall_sec": float(total_train_sec),
        "history": history,
        "test_probs": test_probs,
    }
