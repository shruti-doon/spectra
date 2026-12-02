"""Element-scoring GUI policy with three phone+web unification variants.

Input tokens:  [queries] [device] [instruction] [screen] [grid...] [elements...] [arg candidates...]
Outputs:       action type, target element (or "none"), text argument
               (candidate index or "none"), scroll direction, optional (x, y).

Unification variants (experiment 2):
  shared      -- one action schema for both devices + a device token, one set of heads.
  per_device  -- shared trunk, *separate heads per device* (each with its own
                 action vocabulary); no device token, the head choice is the device signal.
  arg_tokens  -- one query token per action argument (TYPE / TARGET / TEXT / DIR),
                 each built from a learned argument-type embedding + device embedding.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..schema import ACTION_TYPES, DEVICE_ACTIONS, DEVICES, DIRECTIONS, ROLES
from .layers import BoxEmbed, Encoder, info_nce

N_TYPES, N_DIRS, N_DEV = len(ACTION_TYPES), len(DIRECTIONS), len(DEVICES)
ARG_SLOTS = ["type", "target", "text", "dir"]


@dataclass
class PolicyConfig:
    text_dim: int = 384
    image_dim: int = 256
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    dropout: float = 0.1
    unify: str = "shared"          # shared | per_device | arg_tokens
    output: str = "element"        # element | coord
    use_screen: bool = True
    use_crops: bool = True
    use_grid: bool = False
    grid_tokens: int = 16
    wm_aux_weight: float = 0.0     # experiment 3
    tau: float = 0.05


def device_type_mask() -> torch.Tensor:
    m = torch.zeros(N_DEV, N_TYPES, dtype=torch.bool)
    for d, dev in enumerate(DEVICES):
        for a in DEVICE_ACTIONS[dev]:
            m[d, ACTION_TYPES.index(a)] = True
    return m


class Heads(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.type_head = nn.Linear(d, N_TYPES)
        self.dir = nn.Linear(d, N_DIRS)
        self.el_q, self.arg_q = nn.Linear(d, d), nn.Linear(d, d)
        self.el_none = nn.Linear(d, 1)
        self.coord = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))


class Policy(nn.Module):
    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = c = cfg
        d = c.d_model
        img = c.image_dim > 0
        self.instr_proj = nn.Linear(c.text_dim, d)
        self.el_txt_proj = nn.Linear(c.text_dim, d)
        # Argument candidates are scored *outside* the trunk (they are many and
        # need no cross-element context): keeps the sequence short and CPU-cheap.
        self.arg_proj = nn.Sequential(nn.Linear(c.text_dim, d), nn.GELU(), nn.Linear(d, d))
        self.box = BoxEmbed(d)
        self.role = nn.Embedding(len(ROLES), d)
        self.seg = nn.Embedding(8, d)  # query, device, instr, screen, grid, element, arg
        self.dev_emb = nn.Embedding(N_DEV, d)
        if img and c.use_screen:
            self.screen_proj = nn.Linear(c.image_dim, d)
        if img and c.use_crops:
            self.el_img_proj = nn.Linear(c.image_dim, d)
        if img and c.use_grid:
            self.grid_proj = nn.Linear(c.image_dim, d)
            self.grid_pos = nn.Parameter(torch.zeros(c.grid_tokens, d))
        n_q = len(ARG_SLOTS) if c.unify == "arg_tokens" else 1
        self.queries = nn.Parameter(torch.randn(n_q, d) * 0.02)
        self.encoder = Encoder(d, c.n_layers, c.n_heads, c.dropout)
        self.el_k, self.arg_k = nn.Linear(d, d), nn.Linear(d, d)
        n_heads = N_DEV if c.unify == "per_device" else 1
        self.heads = nn.ModuleList([Heads(d) for _ in range(n_heads)])
        self.register_buffer("type_mask", device_type_mask(), persistent=False)
        if c.wm_aux_weight > 0 and img:
            self.aux_type = nn.Embedding(N_TYPES, d)
            self.aux_dir = nn.Embedding(N_DIRS + 1, d)
            self.aux_none = nn.Parameter(torch.zeros(d))
            self.aux_pred = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, c.image_dim))

    # ------------------------------------------------------------------ #
    def encode(self, b: dict) -> dict:
        c = self.cfg
        B = b["instr"].shape[0]
        toks, keep = [], []

        def push(x, seg, k=None):
            toks.append(x + self.seg.weight[seg])
            keep.append(torch.ones(x.shape[:2], dtype=torch.bool, device=x.device) if k is None else k)

        q = self.queries[None].expand(B, -1, -1)
        if c.unify == "arg_tokens":
            q = q + self.dev_emb(b["device"])[:, None]
        push(q, 0)
        if c.unify != "per_device":
            push(self.dev_emb(b["device"])[:, None], 1)
        push(self.instr_proj(b["instr"])[:, None], 2)
        if hasattr(self, "screen_proj"):
            push(self.screen_proj(b["screen"])[:, None], 3)
        if hasattr(self, "grid_proj"):
            push(self.grid_proj(b["grid"]) + self.grid_pos, 4)
        el = self.el_txt_proj(b["el_txt"]) + self.box(b["el_box"]) + self.role(b["el_role"])
        if hasattr(self, "el_img_proj"):
            el = el + self.el_img_proj(b["el_img"])
        n_before = sum(t.shape[1] for t in toks)
        push(el, 5, b["el_mask"])
        h = self.encoder(torch.cat(toks, 1), torch.cat(keep, 1))
        return {"q": h[:, :q.shape[1]], "el": h[:, n_before:], "arg": self.arg_proj(b["arg_txt"])}

    def _apply_heads(self, H: Heads, enc: dict, b: dict) -> dict:
        q = enc["q"]
        if self.cfg.unify == "arg_tokens":
            qt, qe, qa, qd = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        else:
            qt = qe = qa = qd = q[:, 0]
        d = qt.shape[-1]
        el_scores = torch.einsum("bd,bnd->bn", H.el_q(qe), self.el_k(enc["el"])) / d ** 0.5
        el_scores = el_scores.masked_fill(~b["el_mask"], -1e4)
        arg_scores = torch.einsum("bd,bnd->bn", H.arg_q(qa), self.arg_k(enc["arg"])) / d ** 0.5
        arg_scores = arg_scores.masked_fill(~b["arg_mask"], -1e4)
        return {
            "type": H.type_head(qt),
            "dir": H.dir(qd),
            "el": torch.cat([el_scores, H.el_none(qe)], -1),     # last index = no element
            "arg": arg_scores,  # only read when the action type takes text
            "coord": torch.sigmoid(H.coord(qe)),
        }

    def forward(self, b: dict) -> dict:
        enc = self.encode(b)
        if self.cfg.unify == "per_device":
            outs = [self._apply_heads(H, enc, b) for H in self.heads]
            dev = b["device"]
            out = {}
            for k in outs[0]:
                stacked = torch.stack([o[k] for o in outs], 0)  # [D, B, ...]
                idx = dev.view(1, -1, *([1] * (stacked.dim() - 2))).expand(1, *stacked.shape[1:])
                out[k] = stacked.gather(0, idx)[0]
            out["type"] = out["type"].masked_fill(~self.type_mask[dev], -1e4)
        else:
            out = self._apply_heads(self.heads[0], enc, b)
        out["_enc"] = enc
        return out

    # ------------------------------------------------------------------ #
    def loss(self, b: dict, out: dict) -> tuple[torch.Tensor, dict]:
        c = self.cfg
        n_el = b["el_txt"].shape[1]
        n_arg = b["arg_txt"].shape[1]
        tgt_el = torch.where(b["target"] >= 0, b["target"], torch.full_like(b["target"], n_el))
        from ..schema import ACTION2ID, TEXT_ACTIONS
        text_types = torch.tensor([ACTION2ID[a] for a in TEXT_ACTIONS], device=b["act_type"].device)
        needs_text = torch.isin(b["act_type"], text_types)
        # text argument: trained only where the type takes text and the gold is reachable
        tgt_arg = torch.where(needs_text & (b["arg_idx"] >= 0), b["arg_idx"],
                              torch.full_like(b["arg_idx"], -100))
        logs = {}
        L_type = F.cross_entropy(out["type"], b["act_type"])
        L_arg = F.cross_entropy(out["arg"], tgt_arg, ignore_index=-100) if (tgt_arg >= 0).any() \
            else out["arg"].sum() * 0
        dir_mask = b["direction"] >= 0
        L_dir = F.cross_entropy(out["dir"][dir_mask], b["direction"][dir_mask]) if dir_mask.any() \
            else out["dir"].sum() * 0
        if c.output == "coord":
            m = b["target"] >= 0
            L_el = F.l1_loss(out["coord"][m], b["click_xy"][m]) * 5 if m.any() else out["coord"].sum() * 0
            # still learn whether the action has *a* target (none vs some element)
            has_t = (b["target"] >= 0).float()
            L_el = L_el + F.binary_cross_entropy_with_logits(-out["el"][:, -1], has_t)
        else:
            L_el = F.cross_entropy(out["el"], tgt_el)
        loss = L_type + L_el + L_arg + 0.5 * L_dir
        logs.update(type=L_type.item(), el=L_el.item(), arg=L_arg.item(), dir=L_dir.item())
        if c.wm_aux_weight > 0 and hasattr(self, "aux_pred"):
            m = b["has_next"]
            if m.sum() > 1:
                enc = out["_enc"]
                B = len(tgt_el)
                ar = torch.arange(B, device=tgt_el.device)
                el_h = torch.cat([enc["el"], self.aux_none.expand(B, 1, -1)], 1)[ar, tgt_el]
                arg_idx = torch.where(tgt_arg >= 0, tgt_arg, torch.full_like(tgt_arg, n_arg))
                arg_h = torch.cat([enc["arg"], torch.zeros_like(enc["arg"][:, :1])], 1)[ar, arg_idx]
                a = self.aux_type(b["act_type"]) + el_h + arg_h + self.aux_dir(b["direction"] + 1)
                z = self.aux_pred(torch.cat([enc["q"][:, 0], a], -1))
                L_wm = info_nce(z[m], b["next_screen"][m], c.tau)
                loss = loss + c.wm_aux_weight * L_wm
                logs["wm"] = L_wm.item()
        return loss, logs


def predict(out: dict) -> dict:
    """Greedy decode; returns per-field predictions (element index n_el = none)."""
    return {"type": out["type"].argmax(-1), "el": out["el"].argmax(-1), "arg": out["arg"].argmax(-1),
            "dir": out["dir"].argmax(-1), "coord": out["coord"]}
