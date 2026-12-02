"""Error analysis: classify every wrong test step into a failure type."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .dataset import CacheSplit
from .evaluate import policy_predictions
from .schema import ACTION_TYPES, DEVICES, TEXT_ACTIONS, normalise_text


def failure_table(model, split: CacheSplit) -> pd.DataFrame:
    idx = split.indices()
    p = policy_predictions(model, split, idx)
    S, L = split.strings, split.labels
    rows = []
    for j, r in enumerate(idx):
        gt_t, pr_t = int(L["act_type"][r]), int(p["pred_type"][j])
        els = S["elements"][r]
        n_el = len(els)
        gt_e, pr_e = int(L["target"][r]), int(p["pred_el"][j])
        pr_e = -1 if pr_e >= n_el else pr_e
        args = S["args"][r]
        gt_a, pr_a = int(L["arg_idx"][r]), int(p["pred_arg"][j])
        if p["step"][j]:
            kind = "correct"
        elif gt_t != pr_t:
            kind = f"type: {ACTION_TYPES[gt_t]}→{ACTION_TYPES[pr_t]}"
        elif not p["el"][j]:
            if gt_e < 0:
                kind = "element: chose an element, gold is none"
            elif pr_e < 0:
                kind = "element: chose none, gold is an element"
            elif els[pr_e][0] and normalise_text(els[pr_e][0]) == normalise_text(els[gt_e][0]):
                kind = "element: same text, wrong instance"
            elif els[pr_e][1] == els[gt_e][1] and not els[gt_e][0]:
                kind = "element: wrong textless element of same role (visual)"
            elif els[pr_e][1] == els[gt_e][1]:
                kind = "element: wrong element of same role"
            else:
                kind = "element: different role"
        elif not p["arg"][j]:
            if gt_a < 0:
                kind = "argument: gold not among candidates"
            else:
                g, q = set(normalise_text(args[gt_a]).split()), set(normalise_text(args[pr_a]).split())
                kind = "argument: overlapping span" if g & q else "argument: unrelated span"
        else:
            kind = "direction"
        rows.append({"row": int(r), "kind": kind, "correct": bool(p["step"][j]),
                     "family": S["families"][r], "device": DEVICES[int(L["device"][r])],
                     "step": int(L["step"][r]), "n_elements": n_el, "goal": S["goals"][r],
                     "gold_type": ACTION_TYPES[gt_t], "pred_type": ACTION_TYPES[pr_t],
                     "gold_el": els[gt_e][0] if gt_e >= 0 else None,
                     "pred_el": els[pr_e][0] if pr_e >= 0 else None,
                     "gold_arg": args[gt_a] if (gt_a >= 0 and ACTION_TYPES[gt_t] in TEXT_ACTIONS) else None,
                     "pred_arg": args[pr_a] if (ACTION_TYPES[pr_t] in TEXT_ACTIONS and pr_a < len(args)) else None,
                     "_gold_box": els[gt_e][2] if gt_e >= 0 else None,
                     "_pred_box": els[pr_e][2] if pr_e >= 0 else None,
                     "screenshot": S["screenshots"][r]})
    return pd.DataFrame(rows)


def confusion(df: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(df["gold_type"], df["pred_type"])


def failure_counts(df: pd.DataFrame) -> pd.Series:
    bad = df[~df["correct"]]
    return pd.Series(Counter(bad["kind"])).sort_values(ascending=False)


def render_failure(row, data_root) -> Image.Image:
    img = Image.open(f"{data_root}/{row['screenshot']}").convert("RGB")
    W, H = img.size
    d = ImageDraw.Draw(img)
    for box, col in ((row["_gold_box"], (0, 180, 0)), (row["_pred_box"], (230, 0, 0))):
        if box is not None:
            d.rectangle([box[0] * W, box[1] * H, box[2] * W, box[3] * H], outline=col, width=3)
    return img


def accuracy_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.groupby(col)["correct"].agg(["mean", "count"]).sort_values("mean")
