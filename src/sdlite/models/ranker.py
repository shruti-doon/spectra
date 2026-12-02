"""Small-scale reproduction of Mind2Web's stage-1 candidate ranking (experiment 7).

Mind2Web ranks every DOM element of a page with a fine-tuned DeBERTa
cross-encoder over (task, previous actions, element), keeps the top-k and hands
them to the action model. Here: a ~0.5M-param scorer over cached MiniLM / CLIP
features, trained listwise, evaluated with Recall@k against two baselines
(random order and zero-shot cosine similarity between task and element text).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..schema import ROLES
from .layers import BoxEmbed

# Deng et al., "Mind2Web: Towards a Generalist Agent for the Web" (NeurIPS 2023),
# candidate generation with DeBERTa-base, Recall@50 on the three test splits.
PAPER_RECALL_AT_50 = {"cross_task": 88.9, "cross_website": 85.3, "cross_domain": 85.7}


class CandidateRanker(nn.Module):
    def __init__(self, text_dim: int, image_dim: int = 0, d: int = 192, use_image: bool = True):
        super().__init__()
        self.q = nn.Linear(text_dim, d)
        self.e_txt = nn.Linear(text_dim, d)
        self.e_img = nn.Linear(image_dim, d) if (image_dim and use_image) else None
        self.box = BoxEmbed(d)
        self.role = nn.Embedding(len(ROLES), d)
        self.mlp = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, b: dict) -> torch.Tensor:
        q = self.q(b["instr"])[:, None].expand(-1, b["el_txt"].shape[1], -1)
        e = self.e_txt(b["el_txt"]) + self.box(b["el_box"]) + self.role(b["el_role"])
        if self.e_img is not None:
            e = e + self.e_img(b["el_img"])
        s = self.mlp(torch.cat([q, e, q * e, (q - e).abs()], -1)).squeeze(-1)
        return s.masked_fill(~b["el_mask"], -1e4)


def recall_at_k(scores: torch.Tensor, b: dict, ks=(1, 5, 10, 50)) -> dict[str, np.ndarray]:
    m = b["target"] >= 0
    gold = scores[torch.arange(len(scores)), b["target"].clamp(min=0)]
    rank = (scores > gold[:, None]).sum(1) + 1
    return {f"R@{k}": (rank[m] <= k).numpy() for k in ks}


def cosine_scores(b: dict) -> torch.Tensor:
    s = torch.einsum("bd,bnd->bn", F.normalize(b["instr"], dim=-1), F.normalize(b["el_txt"], dim=-1))
    return s.masked_fill(~b["el_mask"], -1e4)


def random_scores(b: dict, gen: torch.Generator) -> torch.Tensor:
    return torch.rand(b["el_mask"].shape, generator=gen).masked_fill(~b["el_mask"], -1e4)
