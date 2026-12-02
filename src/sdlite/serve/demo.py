"""Gradio demo: screenshot + instruction -> predicted action drawn on screen,
plus the world model's top-K reranking and the nearest real screenshot to each
imagined next screen ("dreams").

    python -m sdlite.serve.demo --bundle artifacts/synth_hash --data data/synth --cache cache/synth_hash
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from ..inference import Predictor
from ..schema import Element

COLORS = [(230, 30, 30), (255, 150, 0), (30, 120, 230), (30, 170, 80), (150, 60, 200)]


def draw(img: Image.Image, res: dict) -> Image.Image:
    img = img.convert("RGB").copy()
    W, H = img.size
    d = ImageDraw.Draw(img)
    for c in reversed(res["candidates"]):
        col = COLORS[(c["rank"] - 1) % len(COLORS)]
        width = 4 if c["rank"] == 1 else 2
        label = f"#{c['rank']} {c['type']}" + (f" '{c['text']}'" if c["text"] else "") + \
                (f" {c['direction']}" if c["direction"] else "")
        if c["bbox"]:
            x1, y1, x2, y2 = c["bbox"]
            d.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=col, width=width)
            d.text((x1 * W + 2, max(0, y1 * H - 12)), label, fill=col)
        else:
            d.text((6, H - 14 * c["rank"] - 4), label, fill=col)
        if c["direction"] and c["rank"] == 1:
            cx, cy = W / 2, H / 2
            dx, dy = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}[c["direction"]]
            d.line([(cx, cy), (cx + dx * W / 4, cy + dy * H / 4)], fill=col, width=5)
    return img


def build(bundle: str, data_root: str | None, cache: str | None, onnx: str | None = None):
    import gradio as gr

    pred = Predictor(bundle, onnx_path=onnx, retrieval_cache=f"{cache}/train" if cache else None,
                     data_root=data_root)
    examples = []
    if cache and data_root:
        s = json.loads((Path(cache) / "test" / "strings.json").read_text())
        meta_dev = __import__("numpy").load(Path(cache) / "test" / "labels.npz")["device"]
        for i in range(len(s["goals"])):
            examples.append({"image": str(Path(data_root) / s["screenshots"][i]), "goal": s["goals"][i],
                             "device": ["phone", "web"][int(meta_dev[i])],
                             "elements": [{"text": t, "role": r, "bbox": b} for t, r, b in s["elements"][i]]})

    def run(image, instruction, device, elements_json, k):
        if image is None or not instruction:
            return None, [], [], "Upload a screenshot and type an instruction."
        els = None
        if elements_json and elements_json.strip():
            els = [Element(text=e.get("text", ""), bbox=e["bbox"], role=e.get("role", "other"))
                   for e in json.loads(elements_json)]
        res = pred.predict(image, instruction, device, els, k=int(k), n_dreams=1)
        rows = [[c["rank"], c["type"], c["element_text"] or "", c["text"] or "", c["direction"] or "",
                 round(c["policy_prob"], 3), None if c["value"] is None else round(c["value"], 3),
                 round(c["score"], 3)] for c in res["candidates"]]
        dreams = [(Image.open(c["dream"][0]["path"]), f"#{c['rank']} {c['type']} (sim {c['dream'][0]['sim']:.2f})")
                  for c in res["candidates"] if c.get("dream")]
        note = (f"Latency: {res['latency_ms']['total']:.0f} ms (encode {res['latency_ms']['encode']:.0f} ms). "
                + ("⚠️ No element list given: using a coarse tile grid as candidates." if res["used_grid_proposals"] else ""))
        return draw(image, res), rows, dreams, note

    def sample():
        if not examples:
            return None, "", "phone", ""
        ex = random.choice(examples)
        return Image.open(ex["image"]), ex["goal"], ex["device"], json.dumps(ex["elements"])

    with gr.Blocks(title="ScreenDreamer-Lite") as demo:
        gr.Markdown("# ScreenDreamer-Lite\nPolicy proposes top-K actions → world model imagines each next "
                    "screen → value head reranks. Runs on CPU.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Screenshot")
                instruction = gr.Textbox(label="Instruction")
                device = gr.Radio(["phone", "web"], value="phone", label="Device")
                k = gr.Slider(1, 5, value=3, step=1, label="K (candidates to rerank)")
                elements = gr.Textbox(label="Elements JSON (optional: [{text, bbox:[x1,y1,x2,y2], role}])", lines=3)
                with gr.Row():
                    btn_s = gr.Button("Random test example")
                    btn = gr.Button("Predict", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Predicted action (#1 thick)")
                note = gr.Markdown()
                table = gr.Dataframe(headers=["rank", "type", "element", "text", "dir", "policy p", "value",
                                              "score"], label="Top-K reranking")
                dreams = gr.Gallery(label="Imagined next screens (nearest real screenshot)", columns=3, height=220)
        btn.click(run, [image, instruction, device, elements, k], [out_img, table, dreams, note])
        btn_s.click(sample, [], [image, instruction, device, elements])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="artifacts/synth_hash")
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--cache", default="cache/synth_hash")
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    build(a.bundle, a.data, a.cache, a.onnx).launch(server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()
