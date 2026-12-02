"""Encode once, cache forever.

Layout of a cache split directory (all arrays float16 unless noted, loaded
with ``np.load(mmap_mode="r")`` so 8 GB laptops are fine):

    meta.json            encoder names, dims, counts, data hash
    instr.npy   [N, Dt]  goal embedding per step
    screen.npy  [N, Di]  pooled screenshot embedding (absent for text-only)
    grid.npy    [N, G, Di] pooled patch grid (optional, exp 1 only)
    next_screen.npy [N, Di]  embedding of the screen after the action
    has_next.npy [N] bool
    el_offsets.npy [N+1] int64; el_img [E, Di]; el_txt [E, Dt]; el_box [E, 4] f32; el_role [E] int16
    arg_offsets.npy [N+1] int64; arg_txt [A, Dt]
    labels.npz   act_type, target, arg_idx, direction, click_xy, device,
                 episode, step, success, is_expert (int / float32)
    strings.json goal / element / argument strings (for error analysis + demo)
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .data.io import split_episodes
from .encoders import build_image_encoder, build_text_encoder, crop_element
from .schema import (ACTION2ID, DEVICE2ID, DIR2ID, Episode, argument_candidates,
                     match_argument, role_id)


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def encode_split(episodes: list[Episode], data_root: Path, out: Path, text_enc, image_enc,
                 grid: int = 0, max_elements: int = 40, chunk_steps: int = 256,
                 use_step_instruction: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = []  # flatten to steps
    for ei, ep in enumerate(episodes):
        for si, st in enumerate(ep.steps):
            nxt = ep.steps[si + 1].screenshot if si + 1 < len(ep.steps) else ep.final_screenshot
            rows.append((ei, si, ep, st, nxt))
    N = len(rows)
    Dt = text_enc.dim
    Di = image_enc.dim if image_enc is not None else 0

    # ---------------- labels + strings (cheap) ---------------- #
    lab = {k: np.full(N, -1, np.int64) for k in
           ("act_type", "target", "arg_idx", "direction", "device", "episode", "step")}
    lab["success"] = np.zeros(N, np.float32)
    lab["is_expert"] = np.zeros(N, np.float32)
    lab["click_xy"] = np.full((N, 2), -1.0, np.float32)
    strings = {"goals": [], "elements": [], "args": [], "episode_ids": [], "screenshots": [],
               "next_screenshots": [], "families": [], "gold_text": []}
    el_offsets, arg_offsets = [0], [0]
    kept_elements = []
    for r, (ei, si, ep, st, nxt) in enumerate(rows):
        els = st.elements
        tgt = st.action.target
        # cap elements, always keeping the target
        idx = list(range(len(els)))
        if len(idx) > max_elements:
            keep = [i for i in idx if i != tgt][: max_elements - (1 if tgt >= 0 else 0)]
            if tgt >= 0:
                keep.append(tgt)
            idx = sorted(keep)
        tgt_new = idx.index(tgt) if tgt >= 0 and tgt in idx else -1
        sel = [els[i] for i in idx]
        kept_elements.append(sel)
        goal = ep.goal
        if use_step_instruction and st.step_instruction:
            goal = f"{ep.goal} || {st.step_instruction}"
        args = argument_candidates(goal, [e.text for e in sel])
        lab["act_type"][r] = ACTION2ID[st.action.type]
        lab["target"][r] = tgt_new
        lab["arg_idx"][r] = match_argument(st.action.text, args)
        lab["direction"][r] = DIR2ID[st.action.direction] if st.action.direction else -1
        lab["device"][r] = DEVICE2ID[ep.device]
        lab["episode"][r], lab["step"][r] = ei, si
        lab["success"][r] = float(ep.success)
        lab["is_expert"][r] = float(st.is_expert)
        if tgt_new >= 0:
            lab["click_xy"][r] = sel[tgt_new].center()
        el_offsets.append(el_offsets[-1] + len(sel))
        arg_offsets.append(arg_offsets[-1] + len(args))
        strings["goals"].append(goal)
        strings["elements"].append([[e.text, e.role, e.bbox] for e in sel])
        strings["args"].append(args)
        strings["episode_ids"].append(ep.episode_id)
        strings["screenshots"].append(st.screenshot)
        strings["next_screenshots"].append(nxt)
        strings["families"].append(ep.meta.get("family", ep.source))
        strings["gold_text"].append(st.action.text)
    E, A = el_offsets[-1], arg_offsets[-1]
    np.save(out / "el_offsets.npy", np.asarray(el_offsets, np.int64))
    np.save(out / "arg_offsets.npy", np.asarray(arg_offsets, np.int64))
    np.savez(out / "labels.npz", **lab)
    np.save(out / "has_next.npy", np.asarray([r[4] is not None for r in rows]))
    with open(out / "strings.json", "w") as fh:
        json.dump(strings, fh)

    # ---------------- embeddings (expensive, chunked to memmaps) ---------------- #
    def mm(name, shape):
        return np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=np.float16, shape=shape)

    instr = mm("instr", (N, Dt))
    el_txt = mm("el_txt", (E, Dt))
    arg_txt = mm("arg_txt", (A, Dt))
    el_box = np.lib.format.open_memmap(out / "el_box.npy", mode="w+", dtype=np.float32, shape=(E, 4))
    el_role = np.lib.format.open_memmap(out / "el_role.npy", mode="w+", dtype=np.int16, shape=(E,))
    if Di:
        screen, next_screen = mm("screen", (N, Di)), mm("next_screen", (N, Di))
        el_img = mm("el_img", (E, Di))
        gridarr = mm("grid", (N, grid * grid, Di)) if grid else None

    # text: unique strings only
    def enc_unique(texts):
        uniq = {t: i for i, t in enumerate(dict.fromkeys(texts))}
        embs = text_enc.encode(list(uniq)) if uniq else np.zeros((0, Dt), np.float32)
        return embs[[uniq[t] for t in texts]] if texts else embs

    instr[:] = enc_unique(strings["goals"])
    all_el = [e.text for sel in kept_elements for e in sel]
    for s in range(0, E, 8192):
        el_txt[s:s + 8192] = enc_unique(all_el[s:s + 8192])
    all_args = [a for args in strings["args"] for a in args]
    for s in range(0, A, 8192):
        arg_txt[s:s + 8192] = enc_unique(all_args[s:s + 8192])
    el_box[:] = np.asarray([e.bbox for sel in kept_elements for e in sel], np.float32).reshape(E, 4)
    el_role[:] = np.asarray([role_id(e.role) for sel in kept_elements for e in sel], np.int16)

    if Di:
        cache_img: dict[str, np.ndarray] = {}  # screenshot path -> pooled emb (next screens repeat)
        crop_cache: dict[str, np.ndarray] = {}
        n_crops = n_crops_encoded = 0
        t0 = time.time()
        for c0 in range(0, N, chunk_steps):
            rs = list(range(c0, min(N, c0 + chunk_steps)))
            paths = list(dict.fromkeys(
                [strings["screenshots"][r] for r in rs] +
                [strings["next_screenshots"][r] for r in rs if strings["next_screenshots"][r]]))
            imgs = {p: Image.open(data_root / p).convert("RGB") for p in paths}
            todo = [p for p in paths if p not in cache_img]
            if todo:
                for p, e in zip(todo, image_enc.encode([imgs[p] for p in todo])):
                    cache_img[p] = e
            for r in rs:
                screen[r] = cache_img[strings["screenshots"][r]]
                nx = strings["next_screenshots"][r]
                next_screen[r] = cache_img[nx] if nx else 0
            if grid:
                g = image_enc.encode_grid([imgs[strings["screenshots"][r]] for r in rs], grid)
                gridarr[c0:c0 + len(rs)] = g
            crops = [crop_element(imgs[strings["screenshots"][r]], e.bbox)
                     for r in rs for e in kept_elements[r]]
            # identical crops recur across consecutive screens of an episode: encode once
            keys = [hashlib.md5(c.tobytes() + bytes(str(c.size), "ascii")).hexdigest() for c in crops]
            todo = {}
            for k, c in zip(keys, crops):
                if k not in crop_cache and k not in todo:
                    todo[k] = c
            tk = list(todo)
            for s in range(0, len(tk), 256):
                embs = image_enc.encode([todo[k] for k in tk[s:s + 256]])
                crop_cache.update(zip(tk[s:s + 256], embs))
            e0 = el_offsets[rs[0]]
            if keys:
                el_img[e0:e0 + len(keys)] = np.stack([crop_cache[k] for k in keys])
            n_crops += len(keys)
            n_crops_encoded += len(tk)
            if len(crop_cache) > 20000:
                crop_cache.clear()
            # keep only the per-image cache for screens likely to recur soon
            if len(cache_img) > 4 * chunk_steps:
                cache_img = dict(list(cache_img.items())[-2 * chunk_steps:])
            print(f"  encoded {min(N, c0 + chunk_steps)}/{N} steps, crops {n_crops_encoded}/{n_crops} unique "
                  f"({time.time() - t0:.0f}s)", flush=True)
        for arr in (screen, next_screen, el_img):
            arr.flush()

    h = hashlib.sha256()
    for k in sorted(lab):
        h.update(lab[k].tobytes())
    h.update(json.dumps(strings["goals"]).encode())
    meta = {"n_steps": N, "n_elements": E, "n_args": A, "text_dim": Dt, "image_dim": Di,
            "grid": grid, "text_encoder": text_enc.name,
            "image_encoder": image_enc.name if image_enc is not None else "none",
            "n_episodes": len(episodes), "max_elements": max_elements,
            "data_hash": h.hexdigest()[:16],
            "arg_coverage": float(np.mean(lab["arg_idx"][np.isin(lab["act_type"], [ACTION2ID[a] for a in ("type", "select", "open_app")])] >= 0))
            if N else 0.0}
    with open(out / "meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def build_cache(episodes: list[Episode], data_root: str | Path, out_dir: str | Path,
                text_encoder: str = "hash", image_encoder: str = "hash", grid: int = 0,
                max_elements: int = 40, val_frac: float = 0.1, test_frac: float = 0.15,
                use_step_instruction: bool = False) -> dict[str, dict]:
    text_enc = build_text_encoder(text_encoder)
    image_enc = build_image_encoder(image_encoder)
    splits = split_episodes(episodes, val_frac, test_frac)
    metas = {}
    for name, eps in splits.items():
        print(f"[cache] {name}: {len(eps)} episodes -> {out_dir}/{name}", flush=True)
        metas[name] = encode_split(eps, Path(data_root), Path(out_dir) / name, text_enc, image_enc,
                                   grid=grid, max_elements=max_elements,
                                   use_step_instruction=use_step_instruction)
    return metas
