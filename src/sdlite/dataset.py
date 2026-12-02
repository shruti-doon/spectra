"""Torch dataset over a cache split, with padding collate and subset helpers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CacheSplit:
    """Memory-mapped view of one cache split."""

    def __init__(self, path: str | Path, load_grid: bool = False):
        p = Path(path)
        self.path = p
        self.meta = json.loads((p / "meta.json").read_text())
        mm = lambda n: np.load(p / f"{n}.npy", mmap_mode="r")
        self.instr = mm("instr")
        self.el_offsets, self.arg_offsets = mm("el_offsets"), mm("arg_offsets")
        self.el_txt, self.el_box, self.el_role = mm("el_txt"), mm("el_box"), mm("el_role")
        self.arg_txt = mm("arg_txt")
        self.has_image = self.meta["image_dim"] > 0
        if self.has_image:
            self.screen, self.next_screen, self.el_img = mm("screen"), mm("next_screen"), mm("el_img")
        self.grid = mm("grid") if (load_grid and self.meta.get("grid")) else None
        self.has_next = mm("has_next")
        lab = np.load(p / "labels.npz")
        self.labels = {k: lab[k] for k in lab.files}
        self._strings = None

    @property
    def strings(self) -> dict:
        if self._strings is None:
            self._strings = json.loads((self.path / "strings.json").read_text())
        return self._strings

    def __len__(self) -> int:
        return self.meta["n_steps"]

    def indices(self, expert_only: bool = True, devices: list[int] | None = None,
                episode_frac: float = 1.0, seed: int = 0) -> np.ndarray:
        """Step indices after filtering. ``episode_frac`` subsamples whole episodes."""
        L = self.labels
        mask = np.ones(len(self), bool)
        if expert_only:
            mask &= (L["is_expert"] > 0) & (L["success"] > 0)
        if devices is not None:
            mask &= np.isin(L["device"], devices)
        if episode_frac < 1.0:
            eps = np.unique(L["episode"][mask])
            rng = np.random.default_rng(seed)
            keep = rng.choice(eps, max(1, int(round(len(eps) * episode_frac))), replace=False)
            mask &= np.isin(L["episode"], keep)
        return np.nonzero(mask)[0]


class StepDataset(Dataset):
    def __init__(self, split: CacheSplit, idx: np.ndarray | None = None):
        self.s = split
        self.idx = np.arange(len(split)) if idx is None else np.asarray(idx)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> dict:
        s, r = self.s, int(self.idx[i])
        e0, e1 = int(s.el_offsets[r]), int(s.el_offsets[r + 1])
        a0, a1 = int(s.arg_offsets[r]), int(s.arg_offsets[r + 1])
        L = s.labels
        item = {
            "row": r,
            "instr": np.asarray(s.instr[r], np.float32),
            "el_txt": np.asarray(s.el_txt[e0:e1], np.float32),
            "el_box": np.asarray(s.el_box[e0:e1], np.float32),
            "el_role": np.asarray(s.el_role[e0:e1], np.int64),
            "arg_txt": np.asarray(s.arg_txt[a0:a1], np.float32),
            "act_type": L["act_type"][r], "target": L["target"][r], "arg_idx": L["arg_idx"][r],
            "direction": L["direction"][r], "device": L["device"][r],
            "click_xy": L["click_xy"][r], "success": L["success"][r],
            "is_expert": L["is_expert"][r], "has_next": bool(s.has_next[r]),
        }
        if s.has_image:
            item["screen"] = np.asarray(s.screen[r], np.float32)
            item["next_screen"] = np.asarray(s.next_screen[r], np.float32)
            item["el_img"] = np.asarray(s.el_img[e0:e1], np.float32)
        if s.grid is not None:
            item["grid"] = np.asarray(s.grid[r], np.float32)
        return item


def collate(items: list[dict]) -> dict[str, torch.Tensor]:
    B = len(items)
    n_el = max(1, max(len(it["el_txt"]) for it in items))
    n_arg = max(1, max(len(it["arg_txt"]) for it in items))
    out: dict[str, torch.Tensor] = {}

    def pad(key, n, extra_shape, dtype=np.float32):
        arr = np.zeros((B, n) + extra_shape, dtype)
        for b, it in enumerate(items):
            v = it[key]
            arr[b, :len(v)] = v
        return torch.from_numpy(arr)

    Dt = items[0]["instr"].shape[-1]
    out["el_txt"] = pad("el_txt", n_el, (Dt,))
    out["el_box"] = pad("el_box", n_el, (4,))
    out["el_role"] = pad("el_role", n_el, (), np.int64)
    el_len = torch.tensor([len(it["el_txt"]) for it in items])
    arg_len = torch.tensor([len(it["arg_txt"]) for it in items])
    out["el_mask"] = torch.arange(n_el)[None] < el_len[:, None]
    out["arg_txt"] = pad("arg_txt", n_arg, (Dt,))
    out["arg_mask"] = torch.arange(n_arg)[None] < arg_len[:, None]
    if "el_img" in items[0]:
        out["el_img"] = pad("el_img", n_el, (items[0]["el_img"].shape[-1],))
    for k in ("instr", "screen", "next_screen", "grid", "click_xy"):
        if k in items[0]:
            out[k] = torch.from_numpy(np.stack([it[k] for it in items]).astype(np.float32))
    for k in ("act_type", "target", "arg_idx", "direction", "device", "row"):
        out[k] = torch.tensor([int(it[k]) for it in items], dtype=torch.long)
    for k in ("success", "is_expert"):
        out[k] = torch.tensor([float(it[k]) for it in items])
    out["has_next"] = torch.tensor([it["has_next"] for it in items])
    return out
