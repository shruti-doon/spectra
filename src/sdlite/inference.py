"""Model bundles and the end-to-end Predictor used by the API and the demo.

screenshot + instruction (+ optional element list) -> encoders -> policy top-K
-> world model imagines each next screen -> value head -> reranked action.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .dataset import collate
from .encoders import build_image_encoder, build_text_encoder, crop_element
from .models.policy import Policy, PolicyConfig
from .models.world_model import ValueHead, WMConfig, WorldModel, action_inputs
from .rerank import top_k_actions
from .schema import (ACTION_TYPES, DEVICE2ID, DIRECTIONS, TEXT_ACTIONS, DIR_ACTIONS, Element,
                     argument_candidates, role_id)


# --------------------------------------------------------------------------- #
# Bundles
# --------------------------------------------------------------------------- #
def save_bundle(out_dir: str | Path, policy: Policy, wm: WorldModel | None, value: ValueHead | None,
                cache_meta: dict, extra: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(policy.cfg), "state": policy.state_dict()}, out / "policy.pt")
    if wm is not None:
        torch.save({"cfg": asdict(wm.cfg), "state": wm.state_dict()}, out / "world_model.pt")
    if value is not None:
        torch.save({"dims": [cache_meta["text_dim"], cache_meta["image_dim"]], "state": value.state_dict()},
                   out / "value.pt")
    (out / "meta.json").write_text(json.dumps({"cache_meta": cache_meta, **(extra or {})}, indent=1))
    return out


def load_bundle(path: str | Path):
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text())
    ck = torch.load(p / "policy.pt", map_location="cpu", weights_only=False)
    policy = Policy(PolicyConfig(**ck["cfg"]))
    policy.load_state_dict(ck["state"])
    policy.eval()
    wm = value = None
    if (p / "world_model.pt").exists():
        ck = torch.load(p / "world_model.pt", map_location="cpu", weights_only=False)
        wm = WorldModel(WMConfig(**ck["cfg"]))
        wm.load_state_dict(ck["state"])
        wm.eval()
    if (p / "value.pt").exists():
        ck = torch.load(p / "value.pt", map_location="cpu", weights_only=False)
        value = ValueHead(*ck["dims"])
        value.load_state_dict(ck["state"])
        value.eval()
    return policy, wm, value, meta


def grid_proposals(device: str, cols: int = 4, rows: int = 8) -> list[Element]:
    """Fallback candidates when no accessibility tree / DOM is supplied: a tile grid."""
    if device == "web":
        cols, rows = 6, 5
    return [Element(text="", bbox=[c / cols, r / rows, (c + 1) / cols, (r + 1) / rows], role="other")
            for r in range(rows) for c in range(cols)]


# --------------------------------------------------------------------------- #
# Predictor
# --------------------------------------------------------------------------- #
class Predictor:
    def __init__(self, bundle: str | Path, onnx_path: str | Path | None = None,
                 retrieval_cache: str | Path | None = None, data_root: str | Path | None = None):
        self.policy, self.wm, self.value, self.meta = load_bundle(bundle)
        cm = self.meta["cache_meta"]
        self.text_enc = build_text_encoder(cm["text_encoder"])
        self.image_enc = build_image_encoder(cm["image_encoder"]) if cm["image_dim"] else None
        self.max_elements = cm.get("max_elements", 40)
        self.ort = None
        if onnx_path:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, torch.get_num_threads())
            self.ort = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        # retrieval index: real next screens from the training cache, to *show* what the
        # world model imagines (nearest real screenshot to the predicted embedding)
        self.index = None
        if retrieval_cache and data_root and self.wm is not None:
            rc = Path(retrieval_cache)
            emb = np.load(rc / "next_screen.npy", mmap_mode="r")
            names = json.loads((rc / "strings.json").read_text())["next_screenshots"]
            keep = [i for i, n in enumerate(names) if n]
            uniq = {}
            for i in keep:
                uniq.setdefault(names[i], i)
            ids = list(uniq.values())
            e = np.asarray(emb[ids], np.float32)
            self.index = (e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8),
                          [str(Path(data_root) / names[i]) for i in ids])

    # ------------------------------------------------------------------ #
    def featurize(self, image: Image.Image, instruction: str, device: str,
                  elements: list[Element] | None) -> tuple[dict, list[Element], list[str]]:
        image = image.convert("RGB")
        if not elements:
            elements = grid_proposals(device)
        elements = elements[: self.max_elements]
        args = argument_candidates(instruction, [e.text for e in elements])
        item = {
            "row": 0,
            "instr": self.text_enc.encode([instruction])[0],
            "el_txt": self.text_enc.encode([e.text for e in elements]),
            "el_box": np.asarray([e.bbox for e in elements], np.float32),
            "el_role": np.asarray([role_id(e.role) for e in elements], np.int64),
            "arg_txt": self.text_enc.encode(args) if args else np.zeros((0, self.text_enc.dim), np.float32),
            "act_type": 0, "target": -1, "arg_idx": -1, "direction": -1,
            "device": DEVICE2ID[device], "click_xy": np.zeros(2, np.float32), "success": 1.0,
            "is_expert": 1.0, "has_next": False,
        }
        if self.image_enc is not None:
            item["screen"] = self.image_enc.encode([image])[0]
            item["next_screen"] = item["screen"]
            item["el_img"] = self.image_enc.encode([crop_element(image, e.bbox) for e in elements])
            if self.policy.cfg.use_grid:
                g = int(round(self.policy.cfg.grid_tokens ** 0.5))
                item["grid"] = self.image_enc.encode_grid([image], g)[0]
        return collate([item]), elements, args

    def _policy_out(self, b: dict) -> dict:
        if self.ort is None:
            with torch.no_grad():
                return self.policy(b)
        feeds = {i.name: b[i.name].numpy() for i in self.ort.get_inputs()}
        names = [o.name for o in self.ort.get_outputs()]
        res = dict(zip(names, self.ort.run(None, feeds)))
        return {k: torch.from_numpy(v) for k, v in res.items()}

    @torch.no_grad()
    def predict(self, image: Image.Image, instruction: str, device: str = "phone",
                elements: list[Element] | None = None, k: int = 3, beta: float | None = None,
                n_dreams: int = 1) -> dict:
        t0 = time.perf_counter()
        proposals = not elements
        b, elements, args = self.featurize(image, instruction, device, elements)
        t_feat = time.perf_counter()
        out = self._policy_out(b)
        cand = top_k_actions(out, k)
        logp = cand["logp"][0]
        values = torch.zeros_like(logp)
        z_next = None
        can_dream = self.wm is not None and self.value is not None and "screen" in b
        if can_dream:
            K = cand["type"].shape[1]
            rep = {kk: (v.repeat_interleave(K, 0) if torch.is_tensor(v) and v.dim() > 0 and len(v) == 1 else v)
                   for kk, v in b.items()}
            a = action_inputs(rep, cand["type"][0], cand["el"][0], cand["arg"][0], cand["dir"][0])
            z_next = self.wm(rep["screen"], **a)
            values = self.value(rep["instr"], rep["screen"], z_next, rep["device"])
        beta = self.meta.get("beta", 1.0) if beta is None else beta
        score = logp + (beta * torch.nn.functional.logsigmoid(values) if can_dream else 0)
        order = score.argsort(descending=True).tolist()
        t_end = time.perf_counter()
        n_el = len(elements)
        cands = []
        for rank, j in enumerate(order):
            ti, ei = int(cand["type"][0, j]), int(cand["el"][0, j])
            ai, di = int(cand["arg"][0, j]), int(cand["dir"][0, j])
            atype = ACTION_TYPES[ti]
            c = {"rank": rank + 1, "type": atype,
                 "element": ei if ei < n_el else None,
                 "bbox": elements[ei].bbox if ei < n_el else None,
                 "element_text": elements[ei].text if ei < n_el else None,
                 "text": args[ai] if (atype in TEXT_ACTIONS and ai < len(args)) else None,
                 "direction": DIRECTIONS[di] if (atype in DIR_ACTIONS and di >= 0) else None,
                 "policy_prob": float(np.exp(float(logp[j]))),
                 "value": float(torch.sigmoid(values[j])) if can_dream else None,
                 "score": float(score[j])}
            if z_next is not None and self.index is not None:
                e = torch.nn.functional.normalize(z_next[j], dim=-1).numpy()
                sims = self.index[0] @ e
                top = np.argsort(-sims)[:n_dreams]
                c["dream"] = [{"path": self.index[1][t], "sim": float(sims[t])} for t in top]
            cands.append(c)
        return {"action": cands[0], "candidates": cands, "n_elements": n_el,
                "used_grid_proposals": proposals,
                "latency_ms": {"encode": 1000 * (t_feat - t0), "decide": 1000 * (t_end - t_feat),
                               "total": 1000 * (t_end - t0)}}
