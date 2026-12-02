"""Metrics: step accuracy, click accuracy, episode success, world-model ranking, value AUC."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from .dataset import CacheSplit, StepDataset, collate
from .schema import ACTION2ID, DEVICES, DIR_ACTIONS, TEXT_ACTIONS

TEXT_IDS = [ACTION2ID[a] for a in TEXT_ACTIONS]
DIR_IDS = [ACTION2ID[a] for a in DIR_ACTIONS]


def _batches(split: CacheSplit, idx, batch_size: int):
    ds = StepDataset(split, idx)
    for s in range(0, len(ds), batch_size):
        yield collate([ds[i] for i in range(s, min(len(ds), s + batch_size))])


def point_in_box(xy: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    return (xy[:, 0] >= box[:, 0]) & (xy[:, 0] <= box[:, 2]) & (xy[:, 1] >= box[:, 1]) & (xy[:, 1] <= box[:, 3])


def step_correct(b: dict, p_type, p_el, p_arg, p_dir, p_xy=None) -> dict[str, torch.Tensor]:
    """Field-wise correctness. Element index ``n_el`` (padded) means "no element"."""
    n_el = b["el_txt"].shape[1]
    gt_el = torch.where(b["target"] >= 0, b["target"], torch.full_like(b["target"], n_el))
    has_t = b["target"] >= 0
    ar = torch.arange(len(gt_el))
    gt_box = b["el_box"][ar, b["target"].clamp(min=0)]
    if p_xy is None:  # element mode: click at the predicted element's centre
        pb = b["el_box"][ar, p_el.clamp(max=n_el - 1)]
        p_xy = torch.stack([(pb[:, 0] + pb[:, 2]) / 2, (pb[:, 1] + pb[:, 3]) / 2], -1)
        p_xy = torch.where((p_el < n_el)[:, None], p_xy, torch.full_like(p_xy, -1))
        el_ok = p_el == gt_el
    else:            # coord mode: element is right if the point lands in the gold box
        el_ok = torch.where(has_t, point_in_box(p_xy, gt_box), p_el == n_el)
    click_ok = point_in_box(p_xy, gt_box) & has_t
    type_ok = p_type == b["act_type"]
    needs_text = torch.isin(b["act_type"], torch.tensor(TEXT_IDS))
    arg_ok = torch.where(needs_text, (p_arg == b["arg_idx"]) & (b["arg_idx"] >= 0), torch.ones_like(type_ok))
    needs_dir = torch.isin(b["act_type"], torch.tensor(DIR_IDS))
    dir_ok = torch.where(needs_dir, p_dir == b["direction"], torch.ones_like(type_ok))
    return {"type": type_ok, "el": el_ok, "arg": arg_ok, "dir": dir_ok, "click": click_ok,
            "has_target": has_t, "needs_text": needs_text, "needs_dir": needs_dir,
            "step": type_ok & el_ok & arg_ok & dir_ok}


def summarise(rows: dict[str, np.ndarray], split: CacheSplit, row_idx: np.ndarray) -> dict:
    def mean(x, m=None):
        x = x if m is None else x[m]
        return float(x.mean()) if len(x) else float("nan")

    m = {
        "n": int(len(row_idx)),
        "step_acc": mean(rows["step"]),
        "type_acc": mean(rows["type"]),
        "element_acc": mean(rows["el"]),
        "click_acc": mean(rows["click"], rows["has_target"]),
        "arg_acc": mean(rows["arg"], rows["needs_text"]),
        "dir_acc": mean(rows["dir"], rows["needs_dir"]),
    }
    dev = split.labels["device"][row_idx]
    for d, name in enumerate(DEVICES):
        if (dev == d).any():
            m[f"step_acc_{name}"] = mean(rows["step"], dev == d)
    ep = split.labels["episode"][row_idx]
    per_ep = defaultdict(list)
    for e, ok in zip(ep, rows["step"]):
        per_ep[e].append(ok)
    m["episode_success"] = float(np.mean([all(v) for v in per_ep.values()])) if per_ep else float("nan")
    return m


@torch.no_grad()
def policy_predictions(model, split: CacheSplit, idx, batch_size: int = 256) -> dict[str, np.ndarray]:
    model.eval()
    acc = defaultdict(list)
    for b in _batches(split, idx, batch_size):
        out = model(b)
        coord = model.cfg.output == "coord"
        p_el = out["el"].argmax(-1)
        if coord:  # none-vs-some decision only
            p_el = torch.where(out["el"][:, -1] > 0, torch.full_like(p_el, out["el"].shape[1] - 1),
                               torch.zeros_like(p_el))
        c = step_correct(b, out["type"].argmax(-1), p_el, out["arg"].argmax(-1), out["dir"].argmax(-1),
                         out["coord"] if coord else None)
        for k, v in c.items():
            acc[k].append(v.numpy())
        acc["pred_type"].append(out["type"].argmax(-1).numpy())
        acc["pred_el"].append(p_el.numpy())
        acc["pred_arg"].append(out["arg"].argmax(-1).numpy())
        acc["n_el"].append(np.full(len(p_el), out["el"].shape[1] - 1))
    return {k: np.concatenate(v) for k, v in acc.items()}


def evaluate_policy(model, split: CacheSplit, idx=None, batch_size: int = 256) -> dict:
    idx = split.indices() if idx is None else idx
    return summarise(policy_predictions(model, split, idx, batch_size), split, idx)


@torch.no_grad()
def evaluate_world_model(wm, split: CacheSplit, idx, batch_size: int = 256) -> dict:
    """Rank the true next screen among the other next screens in a fixed-size batch."""
    from .models.world_model import action_inputs

    wm.eval()
    ranks, copy_ranks, cos = [], [], []
    for b in _batches(split, idx, batch_size):
        if len(b["instr"]) < 2:
            continue
        a = action_inputs(b, b["act_type"], b["target"], b["arg_idx"], b["direction"])
        pred = wm(b["screen"], **a)
        tgt = torch.nn.functional.normalize(b["next_screen"], dim=-1)
        for p, store in ((pred, ranks), (b["screen"], copy_ranks)):
            s = torch.nn.functional.normalize(p, dim=-1) @ tgt.T
            r = (s > s.diag()[:, None]).sum(1) + 1
            store.append(r.numpy())
        cos.append(torch.nn.functional.cosine_similarity(pred, b["next_screen"]).numpy())
    r, cr = np.concatenate(ranks), np.concatenate(copy_ranks)
    return {"top1": float((r == 1).mean()), "top5": float((r <= 5).mean()), "mrr": float((1 / r).mean()),
            "copy_top1": float((cr == 1).mean()), "copy_mrr": float((1 / cr).mean()),
            "cos": float(np.concatenate(cos).mean()), "batch": batch_size}


def auc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y > 0.5], s[y <= 0.5]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def evaluate_value(v, wm, split: CacheSplit, idx, seed: int = 0, batch_size: int = 256) -> dict:
    from .train import value_batch

    gen = torch.Generator().manual_seed(seed + 999)
    ys, ss = [], []
    for b in _batches(split, idx, batch_size):
        g, zn, zx, d, y = value_batch(b, wm, gen)
        ss.append(v(g, zn, zx, d).numpy())
        ys.append(y.numpy())
    y, s = np.concatenate(ys), np.concatenate(ss)
    return {"auc": auc(y, s), "acc": float(((s > 0) == (y > 0.5)).mean())}
