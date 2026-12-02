"""The seven experiments, each run over several seeds and aggregated.

Every run is logged (git commit, data hash, config, metrics) via ``Tracker``;
each experiment writes ``results/<exp>.json`` and ``results/<exp>.md`` with
mean ± std and a 95% t-interval over seeds.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .dataset import CacheSplit
from .evaluate import _batches, evaluate_policy, evaluate_world_model, policy_predictions, summarise
from .models.ranker import PAPER_RECALL_AT_50, CandidateRanker, cosine_scores, random_scores, recall_at_k
from .rerank import oracle_at_k, rerank_eval, tune_beta
from .tracking import Tracker
from .train import (loader, mixture_weights, policy_config, set_seed, train_policy, train_value,
                    train_world_model, wm_indices)

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
VISUAL_FAMILIES = {"phone_icon", "web_icon", "phone_toggle", "web_filter"}


class Ctx:
    def __init__(self, caches: dict[str, str], train_cfg: dict, policy_overrides: dict, seeds: list[int],
                 results_dir: str | Path, tracker: Tracker, log=print):
        self.cache_paths = caches
        self.tcfg, self.pover, self.seeds = train_cfg, policy_overrides, seeds
        self.results = Path(results_dir)
        self.results.mkdir(parents=True, exist_ok=True)
        self.tracker, self.log = tracker, log
        self._splits: dict[tuple, tuple] = {}

    def splits(self, key: str = "default", grid: bool = False):
        k = (key, grid)
        if k not in self._splits:
            p = Path(self.cache_paths[key])
            self._splits[k] = tuple(CacheSplit(p / s, load_grid=grid) for s in ("train", "val", "test"))
        return self._splits[k]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def family_breakdown(split: CacheSplit, idx, preds) -> dict:
    fam = np.asarray(split.strings["families"])[idx]
    vis = np.isin(fam, list(VISUAL_FAMILIES))
    out = {}
    if vis.any():
        out["step_acc_visual"] = float(preds["step"][vis].mean())
    if (~vis).any():
        out["step_acc_nonvisual"] = float(preds["step"][~vis].mean())
    return out


def run_policy(ctx: Ctx, exp: str, variant: str, seed: int, overrides: dict | None = None,
               cache: str = "default", grid: bool = False, train_idx_fn=None, weights_fn=None,
               test_devices: dict[str, list[int]] | None = None) -> dict:
    tr, va, te = ctx.splits(cache, grid)
    ov = {**ctx.pover, **(overrides or {})}
    pcfg = policy_config(tr, ov)
    idx = train_idx_fn(tr) if train_idx_fn else tr.indices()
    w = weights_fn(tr, idx) if weights_fn else None
    ctx.log(f"[{exp}] {variant} seed={seed} train_steps={len(idx)}")
    model, info = train_policy(tr, va, pcfg, ctx.tcfg, seed, idx, w, log=ctx.log)
    te_idx = te.indices()
    preds = policy_predictions(model, te, te_idx)
    m = summarise(preds, te, te_idx)
    m.update(family_breakdown(te, te_idx, preds))
    m["params"] = sum(p.numel() for p in model.parameters())
    m["train_time_s"] = info["train_time_s"]
    m["best_val_step_acc"] = info["best_val_step_acc"]
    ctx.tracker.log_run(f"{variant}_s{seed}", exp, {"variant": variant, "seed": seed, "policy": asdict(pcfg),
                                                     "train": ctx.tcfg, "cache": ctx.cache_paths[cache]},
                        m, tr.meta["data_hash"])
    return m


def aggregate(results: dict[str, list[dict]], metrics: list[str]) -> list[dict]:
    rows = []
    for variant, runs in results.items():
        row = {"variant": variant, "n_seeds": len(runs)}
        for k in metrics:
            vals = np.array([r[k] for r in runs if k in r and r[k] == r[k]], float)
            if len(vals):
                sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                ci = T95.get(len(vals), 1.96) * sd / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
                row[k] = {"mean": float(vals.mean()), "std": sd, "ci95": float(ci), "values": vals.tolist()}
        rows.append(row)
    return rows


def write_report(ctx: Ctx, exp: str, title: str, question: str, rows: list[dict], metrics: list[str],
                 notes: str = "") -> None:
    pct = lambda k: not any(s in k for s in ("latency", "time", "params", "beta", "K", "avg_candidates"))
    lines = [f"# {title}", "", f"**Question.** {question}", "",
             f"Seeds: {ctx.seeds} · data hash `{ctx.splits()[0].meta['data_hash']}` · "
             f"encoder `{ctx.splits()[0].meta['image_encoder']}+{ctx.splits()[0].meta['text_encoder']}`", "",
             "| variant | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
    for r in rows:
        cells = []
        for k in metrics:
            if k not in r:
                cells.append("–")
            elif pct(k):
                cells.append(f"{100 * r[k]['mean']:.1f} ± {100 * r[k]['ci95']:.1f}")
            else:
                cells.append(f"{r[k]['mean']:.2f} ± {r[k]['ci95']:.2f}")
        lines.append(f"| {r['variant']} | " + " | ".join(cells) + " |")
    lines += ["", "Values are mean ± 95% t-interval over seeds (accuracies in %).", ""]
    if notes:
        lines += [notes, ""]
    (ctx.results / f"{exp}.md").write_text("\n".join(lines))
    (ctx.results / f"{exp}.json").write_text(json.dumps({"title": title, "question": question, "rows": rows},
                                                        indent=1))
    ctx.log("\n".join(lines))


# --------------------------------------------------------------------------- #
# experiments
# --------------------------------------------------------------------------- #
def exp1_output(ctx: Ctx) -> None:
    res = defaultdict(list)
    for seed in ctx.seeds:
        res["element scoring"].append(run_policy(ctx, "exp1", "element", seed, {"use_grid": True}, grid=True))
        res["coordinate regression"].append(
            run_policy(ctx, "exp1", "coord", seed, {"use_grid": True, "output": "coord"}, grid=True))
    mets = ["click_acc", "element_acc", "step_acc", "episode_success"]
    write_report(ctx, "exp1_output", "Exp 1 — Element scoring vs coordinate regression",
                 "Which action output works better?", aggregate(res, mets), mets,
                 "Both variants see identical inputs (instruction, screen, 4×4 pooled patch grid, element "
                 "tokens). `click_acc` = predicted click point inside the gold element box (element scoring "
                 "clicks the predicted element's centre).")


def exp2_unify(ctx: Ctx) -> None:
    res = defaultdict(list)
    for seed in ctx.seeds:
        for u in ("shared", "per_device", "arg_tokens"):
            res[f"(a/b/c) {u}"].append(run_policy(ctx, "exp2", u, seed, {"unify": u}))
        for d, name in ((0, "phone"), (1, "web")):
            res[f"single-device: {name} only"].append(run_policy(
                ctx, "exp2", f"{name}_only", seed, {"unify": "shared"},
                train_idx_fn=lambda tr, d=d: tr.indices(devices=[d])))
    mets = ["step_acc", "step_acc_phone", "step_acc_web", "type_acc", "element_acc", "episode_success"]
    write_report(ctx, "exp2_unify", "Exp 2 — One model for phone + web",
                 "Can one model serve both, and does each device's data help the other?",
                 aggregate(res, mets), mets,
                 "Cross-device transfer = (a/b/c) phone accuracy vs *phone only* phone accuracy (and same for "
                 "web). Single-device rows are evaluated on both devices; the off-device number is zero-shot.")


def exp3_wm_aux(ctx: Ctx, fracs=(0.1, 0.25, 1.0), weight: float = 0.5) -> None:
    res = defaultdict(list)
    for seed in ctx.seeds:
        for f in fracs:
            fn = lambda tr, f=f, seed=seed: tr.indices(episode_frac=f, seed=seed)
            res[f"{int(f * 100)}% data, policy only"].append(
                run_policy(ctx, "exp3", f"frac{f}_aux0", seed, {"wm_aux_weight": 0.0}, train_idx_fn=fn))
            res[f"{int(f * 100)}% data, + WM loss (λ={weight})"].append(
                run_policy(ctx, "exp3", f"frac{f}_aux{weight}", seed, {"wm_aux_weight": weight}, train_idx_fn=fn))
    mets = ["step_acc", "element_acc", "type_acc", "episode_success"]
    write_report(ctx, "exp3_wm_aux", "Exp 3 — World-model auxiliary loss vs data size",
                 "Does predicting the next screen make learning more data-efficient?", aggregate(res, mets), mets,
                 "Same optimisation budget for every fraction (early stopping on validation). Subsampling is by "
                 "whole episodes with a seed-dependent subset.")


def exp4_rerank(ctx: Ctx, Ks=(1, 3, 5)) -> None:
    tr, va, te = ctx.splits()
    if not tr.has_image:
        ctx.log("[exp4] skipped: needs screenshot embeddings")
        return
    res = defaultdict(list)
    wm_res = defaultdict(list)
    for seed in ctx.seeds:
        pcfg = policy_config(tr, ctx.pover)
        pol, _ = train_policy(tr, va, pcfg, ctx.tcfg, seed, log=ctx.log)
        wm, wi = train_world_model(tr, va, ctx.tcfg, seed, log=ctx.log)
        val, vi = train_value(tr, va, wm, ctx.tcfg, seed, log=ctx.log, policy=pol)
        wmm = evaluate_world_model(wm, te, wm_indices(te))
        wm_res["world model (test)"].append({**wmm, "value_auc": vi["val"]["auc"]})
        for K in Ks:
            beta, _ = tune_beta(pol, wm, val, va, va.indices(), K) if K > 1 else (0.0, None)
            m = rerank_eval(pol, wm, val, te, te.indices(), K, beta)
            m["oracle_at_k"] = oracle_at_k(pol, te, te.indices(), K)
            res[f"K={K}"].append(m)
            ctx.tracker.log_run(f"K{K}_s{seed}", "exp4", {"K": K, "seed": seed, "beta": beta}, m,
                                tr.meta["data_hash"])
    mets = ["step_acc", "oracle_at_k", "episode_success", "beta", "latency_ms_per_step"]
    rows = aggregate(res, mets)
    wm_rows = aggregate(wm_res, ["top1", "copy_top1", "mrr", "copy_mrr", "value_auc"])
    write_report(ctx, "exp4_rerank", "Exp 4 — World-model reranking",
                 "How much accuracy does reranking add, and at what latency?", rows, mets,
                 "β (weight on the value of the imagined next screen) is tuned on validation per K; β=0 recovers "
                 "the policy's own ranking. `oracle_at_k` = gold action anywhere in the top-K (upper bound). "
                 "Latency = policy + WM + value for a batch of 128, per step, on this CPU.\n\n"
                 "World model / value head (test, in-batch ranking among 256 next screens):\n\n"
                 + "\n".join(f"- {k}: {100 * v['mean']:.1f} ± {100 * v['ci95']:.1f}"
                             for k, v in wm_rows[0].items() if isinstance(v, dict)))


def exp5_mixture(ctx: Ctx, weights=(0.25, 0.5, 0.75)) -> None:
    res = defaultdict(list)
    for seed in ctx.seeds:
        res["phone only"].append(run_policy(ctx, "exp5", "phone_only", seed,
                                            train_idx_fn=lambda tr: tr.indices(devices=[0])))
        res["web only"].append(run_policy(ctx, "exp5", "web_only", seed,
                                          train_idx_fn=lambda tr: tr.indices(devices=[1])))
        res["natural mix"].append(run_policy(ctx, "exp5", "natural", seed))
        for w in weights:
            res[f"mix phone={w:.2f}"].append(run_policy(
                ctx, "exp5", f"mix{w}", seed, weights_fn=lambda tr, idx, w=w: mixture_weights(tr, idx, w)))
    mets = ["step_acc", "step_acc_phone", "step_acc_web", "episode_success"]
    write_report(ctx, "exp5_mixture", "Exp 5 — Data mixture", "Which mix gives the best results?",
                 aggregate(res, mets), mets,
                 "Mixtures re-weight sampling (with replacement) so the given fraction of draws are phone steps.")


def exp6_encoder(ctx: Ctx, encoders: list[str]) -> None:
    res = defaultdict(list)
    for seed in ctx.seeds:
        for enc in encoders:
            if enc not in ctx.cache_paths:
                ctx.log(f"[exp6] no cache for {enc}, skipping")
                continue
            res[enc].append(run_policy(ctx, "exp6", enc, seed, cache=enc))
        base = encoders[0] if encoders and encoders[0] in ctx.cache_paths else "default"
        res["text-only"].append(run_policy(ctx, "exp6", "text_only", seed,
                                           {"use_screen": False, "use_crops": False}, cache=base))
    mets = ["step_acc", "step_acc_visual", "step_acc_nonvisual", "element_acc", "episode_success"]
    write_report(ctx, "exp6_encoder", "Exp 6 — Encoder choice", "Does the screenshot even help?",
                 aggregate(res, mets), mets,
                 "Text-only uses the same text encoder and element boxes but no screenshot / crop embeddings. "
                 "`visual` = task families whose answer depends on pixels (icon-only buttons, switch / checkbox "
                 "state); `nonvisual` = the rest.")


def exp7_ranker(ctx: Ctx, steps: int = 1500) -> None:
    tr, va, te = ctx.splits()
    res = defaultdict(list)
    ks = (1, 5, 10, 50)
    for seed in ctx.seeds:
        set_seed(seed)
        for use_img in ([True, False] if tr.has_image else [False]):
            model = CandidateRanker(tr.meta["text_dim"], tr.meta["image_dim"], use_image=use_img)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
            idx = tr.indices()
            idx = idx[tr.labels["target"][idx] >= 0]
            dl = loader(tr, idx, ctx.tcfg["batch_size"], True, seed)
            step = 0
            while step < steps:
                for b in dl:
                    loss = torch.nn.functional.cross_entropy(model(b), b["target"])
                    opt.zero_grad(); loss.backward(); opt.step()
                    step += 1
                    if step >= steps:
                        break
            model.eval()
            name = "small ranker (text+image)" if use_img else "small ranker (text only)"
            res[name].append(_ranker_eval(lambda b: model(b), te, ks))
        gen = torch.Generator().manual_seed(seed)
        res["zero-shot cosine"].append(_ranker_eval(cosine_scores, te, ks))
        res["random"].append(_ranker_eval(lambda b: random_scores(b, gen), te, ks))
    mets = [f"R@{k}" for k in ks] + ["avg_candidates"]
    write_report(ctx, "exp7_ranker", "Exp 7 — Mind2Web candidate-ranking stage, small scale",
                 "How close do you get to the paper's numbers, and why?", aggregate(res, mets), mets,
                 f"Paper (DeBERTa-base cross-encoder, Recall@50): {PAPER_RECALL_AT_50}. Mind2Web pages have "
                 "hundreds of candidates; when `avg_candidates` ≤ 50 here, R@50 is trivially 100% and R@1/R@5 "
                 "are the informative numbers. Run on the Mind2Web cache for a like-for-like comparison.")


@torch.no_grad()
def _ranker_eval(score_fn, split: CacheSplit, ks) -> dict:
    idx = split.indices()
    idx = idx[split.labels["target"][idx] >= 0]
    acc = defaultdict(list)
    n_c = []
    for b in _batches(split, idx, 256):
        for k, v in recall_at_k(score_fn(b), b, ks).items():
            acc[k].append(v)
        n_c.append(b["el_mask"].sum(1).numpy())
    out = {k: float(np.concatenate(v).mean()) for k, v in acc.items()}
    out["avg_candidates"] = float(np.concatenate(n_c).mean())
    return out


EXPERIMENTS = {"exp1": exp1_output, "exp2": exp2_unify, "exp3": exp3_wm_aux, "exp4": exp4_rerank,
               "exp5": exp5_mixture, "exp6": exp6_encoder, "exp7": exp7_ranker}
