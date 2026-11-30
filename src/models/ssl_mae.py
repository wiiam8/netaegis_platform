"""Masked autoencoder (Transformer) sur des séquences d'embeddings de flux.

Inspiré de GraphIDS (Guerra et al.) : les embeddings produits par l'encodeur sont groupés en
séquences de flux consécutifs ; une partie est masquée (jeton appris) et reconstruite par un
Transformer. L'erreur de reconstruction d'un flux masqué sert de score d'anomalie. Entraîné
uniquement sur le trafic bénin. Version simplifiée : encodeur et MAE sont entraînés séparément
(pas d'optimisation conjointe), à nommer « inspiré de GraphIDS ».
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class Chunks:
    """Séquences de flux : x [C, L, d], valid [C, L], rows [C, L] (indice de ligne ou -1)."""

    x: torch.Tensor
    valid: torch.Tensor
    rows: torch.Tensor


def make_chunks(emb: np.ndarray, day: np.ndarray, chunk_len: int) -> Chunks:
    """Découpe des flux déjà triés par (day, ts_end) en séquences de `chunk_len` sans franchir un jour.

    Les lignes de `emb` doivent être dans l'ordre chronologique par jour (load_flows le garantit).
    """
    n, dim = emb.shape
    day_codes = np.unique(day, return_inverse=True)[1]
    boundaries = np.r_[True, day_codes[1:] != day_codes[:-1]]
    run_start = np.maximum.accumulate(np.where(boundaries, np.arange(n), 0))
    rank = np.arange(n) - run_start
    run_id = np.cumsum(boundaries) - 1
    chunk_key = run_id.astype(np.int64) * (n + 1) + rank // chunk_len
    chunk_id = np.unique(chunk_key, return_inverse=True)[1]
    position = rank % chunk_len
    n_chunks = int(chunk_id.max()) + 1 if n else 0
    x = np.zeros((n_chunks, chunk_len, dim), dtype=np.float32)
    valid = np.zeros((n_chunks, chunk_len), dtype=bool)
    rows = np.full((n_chunks, chunk_len), -1, dtype=np.int64)
    x[chunk_id, position] = emb
    valid[chunk_id, position] = True
    rows[chunk_id, position] = np.arange(n)
    return Chunks(torch.from_numpy(x), torch.from_numpy(valid), torch.from_numpy(rows))


class MaskedFlowAutoencoder(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        chunk_len: int = 64,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        ff_mult: int = 4,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()
        self.chunk_len = chunk_len
        self.causal = causal
        self.in_proj = nn.Linear(emb_dim, d_model)
        self.mask_token = nn.Parameter(torch.randn(d_model) * 0.02)
        self.pos = nn.Embedding(chunk_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_model * ff_mult, dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, emb_dim))
        causal_mask = torch.triu(torch.ones(chunk_len, chunk_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """x [B,L,d], mask [B,L] (True = masqué), valid [B,L] -> reconstruction [B,L,d]."""
        h = self.in_proj(x)
        h = torch.where(mask.unsqueeze(-1), self.mask_token.to(h.dtype).expand_as(h), h)
        h = h + self.pos(torch.arange(x.shape[1], device=x.device))
        out = self.encoder(
            h,
            mask=self.causal_mask[: x.shape[1], : x.shape[1]] if self.causal else None,
            src_key_padding_mask=~valid,
        )
        return torch.nan_to_num(self.out(out))


def random_mask(valid: torch.Tensor, ratio: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Masque aléatoire sur les positions valides, au moins une position masquée par séquence."""
    noise = torch.rand(valid.shape, generator=generator, device=valid.device)
    noise = noise.masked_fill(~valid, 2.0)
    mask = (noise < ratio) & valid
    first = noise.argmin(dim=1)
    forced = torch.zeros_like(mask)
    forced[torch.arange(len(mask)), first] = True
    return mask | (forced & valid)


def masked_loss(recon: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    err = ((recon - target) ** 2).mean(dim=-1)
    return err[mask].mean()


@torch.no_grad()
def score_chunks(
    model: MaskedFlowAutoencoder,
    chunks: Chunks,
    stride: int,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Erreur de reconstruction par flux (ordre des lignes d'origine).

    `stride` passes déterministes : à la passe r, les positions p avec p % stride == r sont
    masquées, de sorte que chaque flux est masqué exactement une fois.
    """
    model.eval()
    n_rows = int(chunks.rows.max().item()) + 1 if chunks.rows.numel() else 0
    scores = np.full(n_rows, np.nan, dtype=np.float32)
    positions = torch.arange(chunks.x.shape[1])
    for start in range(0, len(chunks.x), batch_size):
        x = chunks.x[start : start + batch_size].to(device)
        valid = chunks.valid[start : start + batch_size].to(device)
        rows = chunks.rows[start : start + batch_size]
        for r in range(stride):
            mask = ((positions % stride == r).to(device).unsqueeze(0) & valid)
            recon = model(x, mask, valid)
            err = ((recon - x) ** 2).mean(dim=-1).cpu()
            sel = mask.cpu()
            scores[rows[sel].numpy()] = err[sel].numpy()
    return scores
