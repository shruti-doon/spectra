"""Training loops for the policy, world model and value head (all CPU)."""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import CacheSplit, StepDataset, collate
from .evaluate import evaluate_policy, evaluate_value, evaluate_world_model
from .models.policy import Policy, PolicyConfig
from .models.world_model import ValueHead, WMConfig, WorldModel, action_inputs
from .schema import ACTION2ID, DEVICE_ACTIONS, DEVICES


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def loader(split: CacheSplit, idx, batch_size: int, shuffle: bool, seed: int = 0,
           weights: np.ndarray | None = None) -> DataLoader:
    ds = StepDataset(split, idx)
    g = torch.Generator().manual_seed(seed)
    if weights is not None:
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(ds),
                                        replacement=True, generator=g)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, collate_fn=collate)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, collate_fn=collate)


def mixture_weights(split: CacheSplit, idx: np.ndarray, phone_weight: float) -> np.ndarray:
    """Per-sample weights so that a fraction ``phone_weight`` of draws are phone steps."""
    dev = split.labels["device"][idx]
    w = np.zeros(len(idx))
    n_p, n_w = (dev == 0).sum(), (dev == 1).sum()
    if n_p:
        w[dev == 0] = phone_weight / n_p
    if n_w:
        w[dev == 1] = (1 - phone_weight) / n_w
    return w


def _cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #
def policy_config(split: CacheSplit, overrides: dict) -> PolicyConfig:
    cfg = PolicyConfig(text_dim=split.meta["text_dim"], image_dim=split.meta["image_dim"])
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    if split.meta.get("grid"):
        cfg.grid_tokens = split.meta["grid"] ** 2
    if cfg.image_dim == 0:
        cfg.use_screen = cfg.use_crops = cfg.use_grid = False
    return cfg


def train_policy(train: CacheSplit, val: CacheSplit, pcfg: PolicyConfig, tcfg: dict, seed: int = 0,
                 train_idx: np.ndarray | None = None, weights: np.ndarray | None = None,
                 log=print) -> tuple[Policy, dict]:
    set_seed(seed)
    model = Policy(pcfg)
    idx = train.indices() if train_idx is None else train_idx
    dl = loader(train, idx, tcfg["batch_size"], True, seed, weights)
    val_idx = val.indices()
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    # fixed optimisation budget in *steps* so data-fraction runs are comparable
    total = tcfg.get("max_steps") or tcfg["epochs"] * len(dl)
    eval_every = max(1, min(len(dl), total // max(1, tcfg.get("n_evals", 8))))
    best, best_state, bad, step = -1.0, None, 0, 0
    hist = []
    t0 = time.time()
    while step < total:
        for b in dl:
            model.train()
            for g in opt.param_groups:
                g["lr"] = tcfg["lr"] * _cosine(step, total, tcfg.get("warmup", 100))
            out = model(b)
            loss, logs = model.loss(b, out)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % eval_every == 0 or step == total:
                m = evaluate_policy(model, val, val_idx, batch_size=256)
                hist.append({"step": step, "loss": loss.item(), **logs, "val_step_acc": m["step_acc"]})
                log(f"    step {step}/{total} loss {loss.item():.3f} val step_acc {m['step_acc']:.3f} "
                    f"({time.time() - t0:.0f}s)")
                if m["step_acc"] > best:
                    best, best_state, bad = m["step_acc"], copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    patience = tcfg.get("patience")
                    if patience and bad >= patience:  # null/0 = run the full schedule, keep best
                        step = total
            if step >= total:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_step_acc": best, "history": hist, "train_time_s": time.time() - t0,
                   "steps": step, "n_train_steps": int(len(idx))}


# --------------------------------------------------------------------------- #
# World model
# --------------------------------------------------------------------------- #
def wm_indices(split: CacheSplit) -> np.ndarray:
    """All transitions with a next screen (expert *and* erroneous actions)."""
    return np.nonzero(np.asarray(split.has_next))[0]


def train_world_model(train: CacheSplit, val: CacheSplit, tcfg: dict, seed: int = 0,
                      d_model: int = 384, log=print) -> tuple[WorldModel, dict]:
    set_seed(seed)
    cfg = WMConfig(text_dim=train.meta["text_dim"], image_dim=train.meta["image_dim"], d_model=d_model)
    wm = WorldModel(cfg)
    dl = loader(train, wm_indices(train), tcfg["batch_size"], True, seed)
    opt = torch.optim.AdamW(wm.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    total = tcfg.get("wm_steps") or tcfg["epochs"] * len(dl)
    best, best_state, step, t0 = -1.0, None, 0, time.time()
    eval_every = max(1, total // 6)
    while step < total:
        for b in dl:
            wm.train()
            for g in opt.param_groups:
                g["lr"] = tcfg["lr"] * _cosine(step, total, 100)
            a = action_inputs(b, b["act_type"], b["target"], b["arg_idx"], b["direction"])
            loss, _ = wm.loss(b["screen"], b["next_screen"], **a)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % eval_every == 0 or step == total:
                m = evaluate_world_model(wm, val, wm_indices(val))
                log(f"    wm step {step}/{total} loss {loss.item():.3f} val top1 {m['top1']:.3f} "
                    f"(copy {m['copy_top1']:.3f})")
                if m["mrr"] > best:
                    best, best_state = m["mrr"], copy.deepcopy(wm.state_dict())
            if step >= total:
                break
    wm.load_state_dict(best_state)
    wm.eval()
    return wm, {"best_val_mrr": best, "train_time_s": time.time() - t0, "config": asdict(cfg)}


# --------------------------------------------------------------------------- #
# Value head
# --------------------------------------------------------------------------- #
def random_wrong_action(b: dict, gen: torch.Generator):
    """Sample a plausible but non-gold action per row (counterfactual negative)."""
    B, n_el = b["el_mask"].shape
    n_valid = b["el_mask"].sum(1)
    types = torch.empty(B, dtype=torch.long)
    for i in range(B):
        vocab = DEVICE_ACTIONS[DEVICES[int(b["device"][i])]]
        types[i] = ACTION2ID[vocab[int(torch.randint(len(vocab), (1,), generator=gen))]]
    # mostly "click on a different element" -- the hard, common negative
    use_click = torch.rand(B, generator=gen) < 0.7
    types = torch.where(use_click, torch.full_like(types, ACTION2ID["click"]), types)
    r = (torch.rand(B, generator=gen) * n_valid.clamp(min=1)).long()
    shift = torch.where(r == b["target"], (r + 1) % n_valid.clamp(min=1), r)
    target = torch.where(n_valid > 1, shift, torch.full_like(r, -1))
    arg = (torch.rand(B, generator=gen) * b["arg_mask"].sum(1).clamp(min=1)).long()
    direction = torch.randint(0, 4, (B,), generator=gen)
    return types, target, arg, direction


@torch.no_grad()
def policy_hard_negative(b: dict, policy, gen: torch.Generator, K: int = 5):
    """A non-gold action from the policy's own top-K: the confusions reranking must fix."""
    from .evaluate import step_correct
    from .rerank import top_k_actions

    cand = top_k_actions(policy(b), K)
    B = len(b["instr"])
    ok = torch.stack([step_correct(b, cand["type"][:, j], cand["el"][:, j], cand["arg"][:, j],
                                   cand["dir"][:, j])["step"] for j in range(K)], 1)
    w = (~ok).float() + 1e-6 * ok.float()          # prefer wrong candidates
    j = torch.multinomial(w, 1, generator=gen).squeeze(1)
    ar = torch.arange(B)
    valid = ~ok[ar, j]
    return cand["type"][ar, j], cand["el"][ar, j], cand["arg"][ar, j], cand["dir"][ar, j], valid


def value_batch(b: dict, wm: WorldModel, gen: torch.Generator, policy=None):
    """Build (goal, z_now, z_next, device, label) tuples for one batch.

    positives: WM(z, gold action) and the real next screen, for expert steps of
               successful episodes.
    negatives: WM(z, random wrong action); real next screen after an injected
               error; real next screen paired with another episode's goal.
    """
    expert = (b["is_expert"] > 0) & (b["success"] > 0) & b["has_next"]
    failed = (b["is_expert"] == 0) & b["has_next"]
    with torch.no_grad():
        z_gold = wm(b["screen"], **action_inputs(b, b["act_type"], b["target"], b["arg_idx"], b["direction"]))
        wt, wtar, warg, wdir = random_wrong_action(b, gen)
        z_bad = wm(b["screen"], **action_inputs(b, wt, wtar, warg, wdir))
        hard = policy_hard_negative(b, policy, gen) if policy is not None else None
        if hard is not None:
            z_hard = wm(b["screen"], **action_inputs(b, *hard[:4]))
    perm = torch.randperm(len(b["instr"]), generator=gen)
    goals, now, nxt, dev, y = [], [], [], [], []

    def add(mask, z, label, goal=None):
        g = b["instr"] if goal is None else goal
        goals.append(g[mask]); now.append(b["screen"][mask]); nxt.append(z[mask])
        dev.append(b["device"][mask]); y.append(torch.full((int(mask.sum()),), float(label)))

    add(expert, z_gold, 1)
    add(expert, b["next_screen"], 1)
    add(expert, z_bad, 0)
    add(failed, b["next_screen"], 0)
    add(expert, b["next_screen"], 0, goal=b["instr"][perm])
    if hard is not None:  # policy confusions, imagined by the world model
        add(expert & hard[4], z_hard, 0)
        add(expert & hard[4], z_gold, 1)  # keep classes balanced
    return torch.cat(goals), torch.cat(now), torch.cat(nxt), torch.cat(dev), torch.cat(y)


def train_value(train: CacheSplit, val: CacheSplit, wm: WorldModel, tcfg: dict, seed: int = 0,
                log=print, policy=None) -> tuple[ValueHead, dict]:
    set_seed(seed)
    v = ValueHead(train.meta["text_dim"], train.meta["image_dim"])
    dl = loader(train, wm_indices(train), tcfg["batch_size"], True, seed)
    opt = torch.optim.AdamW(v.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    total = tcfg.get("value_steps") or max(1, tcfg["epochs"] // 2) * len(dl)
    step, t0 = 0, time.time()
    while step < total:
        for b in dl:
            v.train()
            g, zn, zx, d, y = value_batch(b, wm, gen, policy)
            loss = F.binary_cross_entropy_with_logits(v(g, zn, zx, d), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step >= total:
                break
    v.eval()
    m = evaluate_value(v, wm, val, wm_indices(val), seed)
    log(f"    value auc {m['auc']:.3f} (on WM-predicted next screens)")
    return v, {"val": m, "train_time_s": time.time() - t0}
