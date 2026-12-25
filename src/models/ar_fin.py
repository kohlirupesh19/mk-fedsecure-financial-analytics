"""Deep learning architectures for financial fraud analytics.

Primary proposed architecture:
  AR-FIN (Adaptive Residual Financial Intelligence Network)
    - (A) Feature embedding layer (Linear + LayerNorm + GELU)
    - (B) Pre-norm residual representation blocks
    - (C) Squeeze-and-Excitation financial behaviour attention module
    - (D) Anomaly-sensitive reconstruction branch (MSE auxiliary loss + score)
    - (E) Classification head (BCE/Focal loss)

All components can be individually disabled for clean ablation studies.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class BehaviourAttention(nn.Module):
    """Lightweight Squeeze-and-Excitation style feature-channel gating."""

    def __init__(self, d_model: int, reduction: int = 4):
        super().__init__()
        hidden = max(d_model // reduction, 8)
        self.gate = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class ARFIN(nn.Module):
    """Adaptive Residual Financial Intelligence Network."""

    def __init__(
        self,
        input_dim: int = 33,
        d_model: int = 64,
        n_res_blocks: int = 2,
        se_reduction: int = 4,
        latent_dim: int = 16,
        dropout: float = 0.2,
        use_residual: bool = True,
        use_attention: bool = True,
        use_anomaly_branch: bool = True,
    ):
        super().__init__()
        self.use_residual = use_residual
        self.use_attention = use_attention
        self.use_anomaly_branch = use_anomaly_branch

        self.embed = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        if use_residual:
            self.blocks = nn.ModuleList(
                [ResidualBlock(d_model, dropout) for _ in range(n_res_blocks)]
            )
        else:
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(d_model, d_model),
                        nn.GELU(),
                        nn.Dropout(dropout),
                    )
                    for _ in range(n_res_blocks)
                ]
            )

        self.attn = BehaviourAttention(d_model, se_reduction) if use_attention else nn.Identity()

        if use_anomaly_branch:
            self.encoder = nn.Sequential(
                nn.Linear(d_model, latent_dim),
                nn.GELU(),
            )
            self.decoder = nn.Linear(latent_dim, d_model)
            head_in = d_model + 1
        else:
            self.encoder = None
            self.decoder = None
            head_in = d_model

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.embed(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.attn(h)

        if self.use_anomaly_branch and self.encoder is not None and self.decoder is not None:
            z = self.encoder(h)
            h_hat = self.decoder(z)
            # Per-sample reconstruction error detached slightly for stability
            recon_err = ((h - h_hat) ** 2).mean(dim=-1, keepdim=True)
            cls_in = torch.cat([h, recon_err], dim=-1)
            logits = self.head(cls_in).squeeze(-1)
            return logits, recon_err.squeeze(-1)
        else:
            logits = self.head(h).squeeze(-1)
            return logits, None


class SimpleMLP(nn.Module):
    def __init__(self, input_dim: int = 33, hidden_dims: tuple[int, ...] = (128, 64), dropout: float = 0.2):
        super().__init__()
        layers = []
        d = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)])
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.net(x).squeeze(-1), None


class FTTransformer(nn.Module):
    """Compact Feature Tokenizer + Transformer for tabular fraud detection."""

    def __init__(
        self,
        input_dim: int = 33,
        d_token: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(input_dim, d_token) * 0.02)
        self.bias = nn.Parameter(torch.zeros(input_dim, d_token))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.Linear(d_token, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        # x: [B, F] -> tokens: [B, F, D]
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        seq = torch.cat([cls, tokens], dim=1)
        out = self.transformer(seq)
        logits = self.head(out[:, 0, :]).squeeze(-1)
        return logits, None


class FraudAutoencoder(nn.Module):
    """Unsupervised autoencoder for anomaly-score based fraud detection."""

    def __init__(self, input_dim: int = 33, hidden_dim: int = 64, latent_dim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def binary_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 10.0,
    gamma: float = 2.0,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=torch.tensor(pos_weight, device=logits.device)
    )
    probs = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    focal_factor = (1.0 - pt).clamp(min=1e-6) ** gamma
    return (focal_factor * bce).mean()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().cpu().reshape(-1) for p in model.parameters()]).double()


def set_flat_params(model: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(flat[offset : offset + n].view_as(p).to(device=p.device, dtype=p.dtype))
            offset += n
