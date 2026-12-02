import io
import json

import numpy as np
import pytest
import torch
from PIL import Image

from sdlite.dataset import StepDataset, collate


def test_onnx_export_parity_and_int8(bundle, splits, tmp_path):
    pytest.importorskip("onnxruntime")
    from sdlite.export import OUTPUTS, export_onnx, input_names, quantize_int8, _session
    from sdlite.inference import load_bundle

    pol, _, _, _ = load_bundle(bundle)
    te = splits[2]
    ds = StepDataset(te, te.indices())
    fp32 = export_onnx(pol, collate([ds[0], ds[1]]), tmp_path / "p.onnx")
    assert not pol.training, "export must leave the policy in eval mode"
    int8 = quantize_int8(fp32, tmp_path / "p8.onnx")
    assert int8.stat().st_size < fp32.stat().st_size
    b = collate([ds[i] for i in range(min(20, len(ds)))])  # different batch + padding than export sample
    sess = _session(fp32)
    res = dict(zip(OUTPUTS, sess.run(None, {n: b[n].numpy() for n in input_names(pol)})))
    with torch.no_grad():
        ref = pol(b)
    for k in OUTPUTS:
        np.testing.assert_allclose(res[k], ref[k].numpy(), atol=1e-3)


def test_predictor_end_to_end(bundle, synth_dir):
    from sdlite.data.io import load_episodes
    from sdlite.inference import Predictor

    p = Predictor(bundle)
    ep = load_episodes(synth_dir / "episodes.jsonl", limit=1)[0]
    st = ep.steps[0]
    img = Image.open(synth_dir / st.screenshot)
    r = p.predict(img, ep.goal, ep.device, st.elements, k=3)
    assert len(r["candidates"]) == 3 and r["candidates"][0]["rank"] == 1
    assert all(c["value"] is not None for c in r["candidates"])
    assert r["candidates"][0]["score"] >= r["candidates"][-1]["score"]
    r2 = p.predict(img, ep.goal, ep.device, None, k=1)  # no elements -> grid proposals
    assert r2["used_grid_proposals"]


def test_api(bundle, synth_dir, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("SDLITE_BUNDLE", str(bundle))
    from sdlite.serve import api

    api.get_predictor.cache_clear()
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    from sdlite.data.io import load_episodes

    ep = load_episodes(synth_dir / "episodes.jsonl", limit=1)[0]
    st = ep.steps[0]
    png = (synth_dir / st.screenshot).read_bytes()
    els = json.dumps([{"text": e.text, "bbox": e.bbox, "role": e.role} for e in st.elements])
    r = client.post("/predict", files={"image": ("s.png", png, "image/png")},
                    data={"instruction": ep.goal, "device": ep.device, "elements": els, "k": "2"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["action"]["type"] and len(body["candidates"]) == 2
    bad = client.post("/predict", files={"image": ("s.png", b"notanimage", "image/png")},
                      data={"instruction": "x", "device": "phone"})
    assert bad.status_code == 400
    bad = client.post("/predict", files={"image": ("s.png", png, "image/png")},
                      data={"instruction": "x", "device": "tv"})
    assert bad.status_code == 400


def test_tracker_writes_json(tmp_path):
    from sdlite.tracking import Tracker

    t = Tracker(tmp_path / "runs", mlflow_uri=None)
    rec = t.log_run("r", "g", {"a": 1}, {"m": 0.5}, "hash123")
    files = list((tmp_path / "runs" / "g").glob("*.json"))
    assert len(files) == 1 and json.loads(files[0].read_text())["data_hash"] == "hash123"
    assert "git_commit" in rec


def test_experiment_aggregate_and_report(tmp_path, cache_dir):
    from sdlite.experiments import Ctx, aggregate, write_report
    from sdlite.tracking import Tracker

    rows = aggregate({"a": [{"step_acc": 0.5}, {"step_acc": 0.7}]}, ["step_acc"])
    assert np.isclose(rows[0]["step_acc"]["mean"], 0.6) and rows[0]["step_acc"]["ci95"] > 0
    ctx = Ctx({"default": str(cache_dir)}, {}, {}, [0, 1], tmp_path, Tracker(tmp_path / "runs"), log=lambda *a: None)
    write_report(ctx, "expX", "T", "Q?", rows, ["step_acc"])
    assert "60.0" in (tmp_path / "expX.md").read_text()
