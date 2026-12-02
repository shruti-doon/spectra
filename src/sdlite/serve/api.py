"""FastAPI service.

    SDLITE_BUNDLE=artifacts/synth_hash uvicorn sdlite.serve.api:app --port 8000

POST /predict (multipart): image, instruction, device=phone|web, elements (JSON list of
{"text", "bbox":[x1,y1,x2,y2] normalised, "role"}; optional), k (int, default 3).
"""
from __future__ import annotations

import io
import json
import os
from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from ..inference import Predictor
from ..schema import DEVICES, Element

app = FastAPI(title="ScreenDreamer-Lite", version="0.1.0")


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    bundle = os.environ.get("SDLITE_BUNDLE", "artifacts/synth_hash")
    onnx = os.environ.get("SDLITE_ONNX") or None
    return Predictor(bundle, onnx_path=onnx, retrieval_cache=os.environ.get("SDLITE_RETRIEVAL_CACHE"),
                     data_root=os.environ.get("SDLITE_DATA_ROOT"))


@app.get("/health")
def health() -> dict:
    p = get_predictor()
    cm = p.meta["cache_meta"]
    return {"status": "ok", "backend": "onnx" if p.ort is not None else "torch",
            "encoders": [cm["image_encoder"], cm["text_encoder"]],
            "world_model": p.wm is not None}


@app.post("/predict")
async def predict(image: UploadFile = File(...), instruction: str = Form(...), device: str = Form("phone"),
                  elements: str | None = Form(None), k: int = Form(3)) -> dict:
    if device not in DEVICES:
        raise HTTPException(400, f"device must be one of {DEVICES}")
    if not 1 <= k <= 10:
        raise HTTPException(400, "k must be in [1, 10]")
    try:
        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "could not decode image")
    els = None
    if elements:
        try:
            els = [Element(text=e.get("text", ""), bbox=[float(v) for v in e["bbox"]], role=e.get("role", "other"))
                   for e in json.loads(elements)]
        except Exception as e:
            raise HTTPException(400, f"bad elements JSON: {e}")
    res = get_predictor().predict(img, instruction, device, els, k=k)
    for c in res["candidates"]:
        c.pop("dream", None)
    return res
