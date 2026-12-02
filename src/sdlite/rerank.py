"""World-model reranking: policy top-K -> imagine next screen -> value -> rerank."""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import torch

from .dataset import CacheSplit
from .evaluate import _batches, step_correct, summarise
from .models.world_model import action_inputs
from .schema import ACTION_TYPES, DIR_ACTIONS, TEXT_ACTIONS

_TEXT = torch.tensor([a in TEXT_ACTIONS for a in ACTION_TYPES])
_DIR = torch.tensor([a in DIR_ACTIONS for a in ACTION_TYPES])


def top_k_actions(out: dict, K: int, k_type: int = 3, k_el: int = 5, k_arg: int = 3, k_dir: int = 2):
    """Enumerate the K most likely *complete* actions under the factored policy.

    Fields that an action type does not use are fixed to their argmax / "none"
    so they neither add nor split probability mass. Returns tensors [B, K]:
    type, el, arg, dir, logp.
    """
    lt, le = out["type"].log_softmax(-1), out["el"].log_softmax(-1)
    la, ld = out["arg"].log_softmax(-1), out["dir"].log_softmax(-1)
    B = lt.shape[0]
    n_arg_none = la.shape[1]  # out-of-range index = "no argument"
    T = lt.topk(min(k_type, lt.shape[1]), -1)
    E = le.topk(min(k_el, le.shape[1]), -1)
    A = la.topk(min(k_arg, la.shape[1]), -1)
    D = ld.topk(k_dir, -1)
    res = {k: [] for k in ("type", "el", "arg", "dir", "logp")}
    for i in range(B):
        cands = []
        for ti, tl in zip(T.indices[i].tolist(), T.values[i].tolist()):
            args = ([(a, v) for a, v in zip(A.indices[i].tolist(), A.values[i].tolist())]
                    if _TEXT[ti] else [(n_arg_none, 0.0)])
            dirs = list(zip(D.indices[i].tolist(), D.values[i].tolist())) if _DIR[ti] else [(-1, 0.0)]
            for ei, el in zip(E.indices[i].tolist(), E.values[i].tolist()):
                for ai, al in args:
                    for di, dl in dirs:
                        cands.append((tl + el + al + dl, ti, ei, ai, di))
        cands.sort(reverse=True)
        cands = cands[:K]
        while len(cands) < K:
            cands.append(cands[-1])
        for lp, ti, ei, ai, di in cands:
            res["type"].append(ti); res["el"].append(ei); res["arg"].append(ai)
            res["dir"].append(di); res["logp"].append(lp)
    return {k: torch.tensor(v).view(B, K) for k, v in res.items()}


@torch.no_grad()
def score_candidates(b: dict, cand: dict, wm, value) -> torch.Tensor:
    """Value logit of the imagined next screen for every candidate: [B, K]."""
    B, K = cand["type"].shape
    rep = {k: (v.repeat_interleave(K, 0) if torch.is_tensor(v) and v.dim() > 0 and len(v) == B else v)
           for k, v in b.items()}
    flat = {k: v.reshape(-1) for k, v in cand.items()}
    a = action_inputs(rep, flat["type"], flat["el"], flat["arg"], flat["dir"])
    z_next = wm(rep["screen"], **a)
    return value(rep["instr"], rep["screen"], z_next, rep["device"]).view(B, K)


@torch.no_grad()
def rerank_eval(policy, wm, value, split: CacheSplit, idx, K: int, beta: float,
                batch_size: int = 128) -> dict:
    """Step metrics after reranking + mean per-step latency (ms) of the whole decision."""
    policy.eval(); wm.eval(); value.eval()
    rows = defaultdict(list)
    t_total, n = 0.0, 0
    for b in _batches(split, idx, batch_size):
        t0 = time.perf_counter()
        out = policy(b)
        cand = top_k_actions(out, K)
        if K > 1 and beta > 0:
            v = score_candidates(b, cand, wm, value)
            score = cand["logp"] + beta * torch.nn.functional.logsigmoid(v)
        else:
            score = cand["logp"]
        j = score.argmax(-1)
        ar = torch.arange(len(j))
        t_total += time.perf_counter() - t0
        n += len(j)
        c = step_correct(b, cand["type"][ar, j], cand["el"][ar, j], cand["arg"][ar, j], cand["dir"][ar, j])
        for k, v in c.items():
            rows[k].append(v.numpy())
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    m = summarise(rows, split, idx)
    m["latency_ms_per_step"] = 1000 * t_total / max(1, n)
    m["K"], m["beta"] = K, beta
    return m


@torch.no_grad()
def oracle_at_k(policy, split: CacheSplit, idx, K: int, batch_size: int = 256) -> float:
    """Upper bound: fraction of steps whose gold action is anywhere in the top-K."""
    hits = []
    for b in _batches(split, idx, batch_size):
        cand = top_k_actions(policy(b), K)
        ok = torch.zeros(len(b["instr"]), dtype=torch.bool)
        for j in range(K):
            c = step_correct(b, cand["type"][:, j], cand["el"][:, j], cand["arg"][:, j], cand["dir"][:, j])
            ok |= c["step"]
        hits.append(ok.numpy())
    return float(np.concatenate(hits).mean())


def tune_beta(policy, wm, value, val: CacheSplit, idx, K: int,
              grid=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0)) -> tuple[float, dict]:
    best_b, best_m = 0.0, None
    for beta in grid:
        m = rerank_eval(policy, wm, value, val, idx, K, beta)
        if best_m is None or m["step_acc"] > best_m["step_acc"] + 1e-9:
            best_b, best_m = beta, m
    return best_b, best_m
