"""Latent world model, value head and the action encoder they share.

World model:  (screen embedding z_t, action) -> predicted z_{t+1}
              trained with in-batch InfoNCE; labels are free (consecutive screenshots).
Value head:   (goal embedding, z) -> P(this screen lies on a successful trajectory)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..schema import ACTION_TYPES, DEVICES, DIRECTIONS, ROLES
from .layers import BoxEmbed, info_nce


@dataclass
class WMConfig:
    text_dim: int = 384
    image_dim: int = 256
    d_model: int = 384
    n_blocks: int = 3
    dropout: float = 0.1
    tau: float = 0.05


class ActionEncoder(nn.Module):
    """Embeds a concrete action using raw (cached) element / argument features."""

    def __init__(self, text_dim: int, image_dim: int, d: int):
        super().__init__()
        self.type_emb = nn.Embedding(len(ACTION_TYPES), d)
        self.dev = nn.Embedding(len(DEVICES), d)
        self.dir = nn.Embedding(len(DIRECTIONS) + 1, d)
        self.role = nn.Embedding(len(ROLES), d)
        self.el_txt = nn.Linear(text_dim, d)
        self.el_img = nn.Linear(image_dim, d)
        self.box = BoxEmbed(d)
        self.arg = nn.Linear(text_dim, d)
        self.none_el = nn.Parameter(torch.zeros(d))

    def forward(self, a_type, device, direction, el_txt, el_img, el_box, el_role, has_el, arg_txt, has_arg):
        el = self.el_txt(el_txt) + self.el_img(el_img) + self.box(el_box) + self.role(el_role)
        el = torch.where(has_el[:, None], el, self.none_el.expand_as(el))
        return (self.type_emb(a_type) + self.dev(device) + self.dir(direction + 1) + el
                + self.arg(arg_txt) * has_arg[:, None].float())


class ResBlock(nn.Module):
    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(4 * d, d))

    def forward(self, x):
        return x + self.net(x)


class WorldModel(nn.Module):
    def __init__(self, cfg: WMConfig):
        super().__init__()
        self.cfg = c = cfg
        self.act = ActionEncoder(c.text_dim, c.image_dim, c.d_model)
        self.z_in = nn.Linear(c.image_dim, c.d_model)
        self.blocks = nn.Sequential(*[ResBlock(c.d_model, c.dropout) for _ in range(c.n_blocks)])
        self.out = nn.Sequential(nn.LayerNorm(c.d_model), nn.Linear(c.d_model, c.image_dim))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)  # start as the copy baseline

    def forward(self, z, **action) -> torch.Tensor:
        h = self.blocks(self.z_in(z) + self.act(**action))
        return z + self.out(h)  # residual: predict the change

    def loss(self, z, z_next, **action):
        pred = self(z, **action)
        L = info_nce(pred, z_next, self.cfg.tau) + (1 - F.cosine_similarity(pred, z_next).mean())
        return L, pred


class ValueHead(nn.Module):
    def __init__(self, text_dim: int, image_dim: int, d: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(text_dim + 2 * image_dim + len(DEVICES), d), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, goal, z_now, z_next, device) -> torch.Tensor:
        dev = F.one_hot(device, len(DEVICES)).float()
        zn = F.normalize(z_next, dim=-1)
        return self.net(torch.cat([goal, F.normalize(z_now, dim=-1), zn, dev], -1)).squeeze(-1)


def action_inputs(batch: dict, a_type, target, arg_idx, direction) -> dict:
    """Gather the raw features of a (possibly hypothetical) action from a collated batch.

    target / arg_idx index into the step's padded element / argument lists; values
    outside the valid range mean "no element" / "no argument".
    """
    B, n_el, _ = batch["el_txt"].shape
    n_arg = batch["arg_txt"].shape[1]
    ar = torch.arange(B, device=a_type.device)
    has_el = (target >= 0) & (target < n_el)
    ti = target.clamp(0, n_el - 1)
    has_arg = (arg_idx >= 0) & (arg_idx < n_arg)
    ai = arg_idx.clamp(0, n_arg - 1)
    el_img = batch["el_img"][ar, ti] if "el_img" in batch else torch.zeros(B, 1)
    return dict(a_type=a_type, device=batch["device"], direction=direction.clamp(min=-1),
                el_txt=batch["el_txt"][ar, ti], el_img=el_img, el_box=batch["el_box"][ar, ti],
                el_role=batch["el_role"][ar, ti], has_el=has_el,
                arg_txt=batch["arg_txt"][ar, ai], has_arg=has_arg)
