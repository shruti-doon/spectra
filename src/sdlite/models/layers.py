"""Small, ONNX-friendly building blocks (no fused/nested-tensor fast paths)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """Pre-LN transformer block with explicit additive attention mask."""

    def __init__(self, d: int, heads: int, dropout: float = 0.1, mlp_ratio: int = 4):
        super().__init__()
        self.h = heads
        self.scale = 1.0 / math.sqrt(d // heads)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(mlp_ratio * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        # x [B, T, d]; bias [B, 1, 1, T] (0 or -1e4)
        B, T, D = x.shape
        qkv = self.qkv(self.ln1(x)).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-1, -2)) * self.scale + bias
        att = self.drop(att.softmax(-1))
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(y))
        return x + self.drop(self.mlp(self.ln2(x)))


class Encoder(nn.Module):
    def __init__(self, d: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        bias = (1.0 - keep.float())[:, None, None, :] * -1e4
        for b in self.blocks:
            x = b(x, bias)
        return self.ln(x)


class BoxEmbed(nn.Module):
    """Fourier features of a normalised box -> d."""

    def __init__(self, d: int, n_freq: int = 8):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(4 * 2 * n_freq + 4, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, box: torch.Tensor) -> torch.Tensor:
        ang = box[..., None] * self.freqs              # [..., 4, F]
        f = torch.cat([ang.sin(), ang.cos()], -1).flatten(-2)
        return self.mlp(torch.cat([f, box], -1))


def info_nce(pred: torch.Tensor, target: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    """Symmetric-free InfoNCE: each prediction must pick its own target in the batch."""
    logits = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T / tau
    return F.cross_entropy(logits, torch.arange(len(pred), device=pred.device))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
