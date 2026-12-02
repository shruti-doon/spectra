"""Hydra entry point: ``python -m sdlite.main cmd=<generate|cache|train|experiment|export|pipeline>``."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs")


def _tracker(cfg):
    from .tracking import Tracker

    return Tracker(cfg.paths.runs, cfg.tracking.uri if cfg.tracking.mlflow else None, cfg.tracking.experiment)


def episodes_path(cfg) -> Path:
    return Path(cfg.paths.data_dir) / "episodes.jsonl"


# --------------------------------------------------------------------------- #
def cmd_generate(cfg) -> Path:
    d = cfg.data
    out = Path(cfg.paths.data_dir)
    if d.source == "synth":
        from .data.synth import generate

        t0 = time.time()
        p = generate(out, d.n_phone, d.n_web, seed=d.gen_seed, fail_rate=d.fail_rate)
        print(f"[generate] synth -> {p} ({time.time() - t0:.0f}s)")
        return p
    if d.source == "mind2web":
        from .data.mind2web import convert

        parts = [convert(out, split=s, max_episodes=d.max_episodes, max_candidates=d.max_elements)
                 for s in d.splits]
    elif d.source == "androidcontrol":
        from .data.androidcontrol import convert

        parts = [convert(list(d.tfrecords), out, max_episodes=d.max_episodes, max_elements=d.max_elements,
                         split_file=d.get("split_file"))]
        if parts[0].name == "episodes.jsonl":
            return parts[0]
    elif d.source == "mixed":
        out.mkdir(parents=True, exist_ok=True)
        parts = []
        # images stay where they are: rewrite screenshot paths relative to the mixed root
        for comp in d.components:
            src = Path(comp) / "episodes.jsonl"
            rel = os.path.relpath(comp, out)
            dst = out / f"{Path(comp).name}.jsonl"
            with open(src) as fi, open(dst, "w") as fo:
                for line in fi:
                    ep = json.loads(line)
                    for st in ep["steps"]:
                        st["screenshot"] = f"{rel}/{st['screenshot']}"
                    if ep.get("final_screenshot"):
                        ep["final_screenshot"] = f"{rel}/{ep['final_screenshot']}"
                    fo.write(json.dumps(ep) + "\n")
            parts.append(dst)
    else:
        raise ValueError(d.source)
    final = episodes_path(cfg)
    with open(final, "w") as fo:
        for p in parts:
            if p != final:
                fo.write(Path(p).read_text())
    print(f"[generate] {d.source} -> {final}")
    return final


def cmd_cache(cfg) -> dict:
    from .cache import build_cache
    from .data.io import load_episodes

    eps = load_episodes(episodes_path(cfg))
    t0 = time.time()
    metas = build_cache(eps, cfg.paths.data_dir, cfg.paths.cache_dir, cfg.encoder.text, cfg.encoder.image,
                        grid=cfg.data.grid if cfg.encoder.image != "none" else 0,
                        max_elements=cfg.data.max_elements, val_frac=cfg.data.val_frac,
                        test_frac=cfg.data.test_frac, use_step_instruction=cfg.data.use_step_instruction)
    print(f"[cache] done in {time.time() - t0:.0f}s: " + json.dumps({k: v["n_steps"] for k, v in metas.items()}))
    return metas


def cmd_train(cfg) -> dict:
    from .dataset import CacheSplit
    from .evaluate import evaluate_policy, evaluate_world_model
    from .inference import save_bundle
    from .rerank import rerank_eval, tune_beta
    from .train import policy_config, train_policy, train_value, train_world_model, wm_indices

    tr, va, te = (CacheSplit(Path(cfg.paths.cache_dir) / s, load_grid=cfg.model.use_grid)
                  for s in ("train", "val", "test"))
    tcfg = OmegaConf.to_container(cfg.train)
    pcfg = policy_config(tr, OmegaConf.to_container(cfg.model))
    print(f"[train] policy {pcfg}")
    policy, pinfo = train_policy(tr, va, pcfg, tcfg, cfg.seed)
    summary = {"policy_test": evaluate_policy(policy, te), "policy_info": {k: v for k, v in pinfo.items()
                                                                          if k != "history"}}
    wm = value = None
    beta = 0.0
    if tr.has_image:
        print("[train] world model")
        wm, _ = train_world_model(tr, va, tcfg, cfg.seed)
        summary["world_model_test"] = evaluate_world_model(wm, te, wm_indices(te))
        print("[train] value head")
        value, vinfo = train_value(tr, va, wm, tcfg, cfg.seed, policy=policy)
        summary["value_val"] = vinfo["val"]
        beta, _ = tune_beta(policy, wm, value, va, va.indices(), K=3)
        summary["rerank_test_K3"] = rerank_eval(policy, wm, value, te, te.indices(), 3, beta)
    save_bundle(cfg.paths.artifacts, policy, wm, value, tr.meta,
                {"beta": beta, "data_dir": cfg.paths.data_dir, "cache_dir": cfg.paths.cache_dir})
    Path(cfg.paths.artifacts, "summary.json").write_text(json.dumps(summary, indent=1))
    _tracker(cfg).log_run(f"train_s{cfg.seed}", "train", OmegaConf.to_container(cfg, resolve=True),
                          {k: v for k, v in summary.items() if isinstance(v, dict)}, tr.meta["data_hash"])
    print(json.dumps(summary, indent=1))
    return summary


def cmd_experiment(cfg) -> None:
    from .experiments import EXPERIMENTS, Ctx

    caches = {"default": cfg.paths.cache_dir}
    for enc in cfg.exp6_encoders:
        p = Path(f"cache/{cfg.data.name}_{enc}")
        if (p / "train" / "meta.json").exists():
            caches[enc] = str(p)
    ctx = Ctx(caches, OmegaConf.to_container(cfg.train), OmegaConf.to_container(cfg.model), list(cfg.seeds),
              cfg.paths.results, _tracker(cfg))
    for name in cfg.experiments:
        t0 = time.time()
        fn = EXPERIMENTS[name]
        if name == "exp6":
            fn(ctx, [e for e in cfg.exp6_encoders])
        else:
            fn(ctx)
        print(f"[experiment] {name} finished in {(time.time() - t0) / 60:.1f} min")


def cmd_export(cfg) -> dict:
    from .dataset import CacheSplit, StepDataset, collate
    from .export import benchmark, export_onnx, quantize_int8
    from .inference import load_bundle

    policy, _, _, meta = load_bundle(cfg.paths.artifacts)
    te = CacheSplit(Path(cfg.paths.cache_dir) / "test", load_grid=policy.cfg.use_grid)
    ds = StepDataset(te, te.indices())
    sample = collate([ds[i] for i in range(2)])
    out = Path(cfg.paths.artifacts)
    fp32 = export_onnx(policy, sample, out / "policy.onnx")
    int8 = quantize_int8(fp32, out / "policy.int8.onnx")
    Path(cfg.paths.results).mkdir(parents=True, exist_ok=True)
    rep = benchmark(policy, te, fp32, int8, out_md=Path(cfg.paths.results) / "deployment.md")
    print(json.dumps(rep, indent=1))
    return rep


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    if cfg.threads:
        torch.set_num_threads(int(cfg.threads))
    cmd = cfg.cmd
    if cmd == "pipeline":
        if not episodes_path(cfg).exists():
            cmd_generate(cfg)
        if not (Path(cfg.paths.cache_dir) / "test" / "meta.json").exists():
            cmd_cache(cfg)
        cmd_train(cfg)
        cmd_export(cfg)
        return
    {"generate": cmd_generate, "cache": cmd_cache, "train": cmd_train, "experiment": cmd_experiment,
     "export": cmd_export}[cmd](cfg)


if __name__ == "__main__":
    main()
