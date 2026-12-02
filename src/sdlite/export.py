"""ONNX export, int8 dynamic quantisation and CPU latency / accuracy benchmark."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .dataset import CacheSplit, StepDataset, collate
from .evaluate import step_correct
from .models.policy import Policy

INPUTS = ["instr", "screen", "el_txt", "el_img", "el_box", "el_role", "el_mask", "arg_txt", "arg_mask", "device"]
OUTPUTS = ["type", "el", "arg", "dir"]


class _Export(torch.nn.Module):
    def __init__(self, policy: Policy, names: list[str]):
        super().__init__()
        self.p, self.names = policy, names

    def forward(self, *xs):
        out = self.p(dict(zip(self.names, xs)))
        return tuple(out[k] for k in OUTPUTS)


def input_names(policy: Policy) -> list[str]:
    names = [n for n in INPUTS if n not in ("screen", "el_img")]
    if hasattr(policy, "screen_proj"):
        names.append("screen")
    if hasattr(policy, "el_img_proj"):
        names.append("el_img")
    if hasattr(policy, "grid_proj"):
        names.append("grid")
    return names


def export_onnx(policy: Policy, sample: dict, path: str | Path, opset: int = 17) -> Path:
    policy.eval()
    names = input_names(policy)
    wrapper = _Export(policy, names).eval()  # exporter restores the wrapper's mode afterwards
    args = tuple(sample[n] for n in names)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dyn = {}
    for n in names:
        axes = {0: "batch"}
        if n.startswith("el_"):
            axes[1] = "n_el"
        if n.startswith("arg_"):
            axes[1] = "n_arg"
        dyn[n] = axes
    dyn.update({"type": {0: "batch"}, "dir": {0: "batch"}, "el": {0: "batch", 1: "n_el1"},
                "arg": {0: "batch", 1: "n_arg"}})
    try:  # legacy TorchScript exporter: most predictable output for dynamic_quantize
        torch.onnx.export(wrapper, args, str(path), input_names=names, output_names=OUTPUTS,
                          dynamic_axes=dyn, opset_version=opset, dynamo=False)
    except Exception as e:
        print(f"[export] legacy exporter failed ({e}); trying dynamo exporter")
        torch.onnx.export(wrapper, args, str(path), input_names=names, output_names=OUTPUTS,
                          dynamic_axes=dyn, opset_version=max(opset, 18), dynamo=True)
    policy.eval()
    return path


def quantize_int8(src: str | Path, dst: str | Path) -> Path:
    import logging

    from onnxruntime.quantization import QuantType, quantize_dynamic

    logging.getLogger().setLevel(logging.WARNING)

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    return Path(dst)


def _session(path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, torch.get_num_threads())
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def benchmark(policy: Policy, split: CacheSplit, onnx_fp32: Path, onnx_int8: Path, n_latency: int = 200,
              out_md: str | Path | None = None) -> dict:
    """Latency at batch 1 (p50/p95) and test step accuracy for torch / ORT fp32 / ORT int8."""
    names = input_names(policy)
    idx = split.indices()
    ds = StepDataset(split, idx)
    sessions = {"onnx_fp32": _session(onnx_fp32), "onnx_int8": _session(onnx_int8)}

    def run(backend, b):
        if backend == "torch":
            with torch.no_grad():
                o = policy(b)
            return {k: o[k] for k in OUTPUTS}
        res = sessions[backend].run(None, {n: b[n].numpy() for n in names})
        return {k: torch.from_numpy(v) for k, v in zip(OUTPUTS, res)}

    report = {}
    singles = [collate([ds[i]]) for i in range(min(n_latency, len(ds)))]
    for backend in ("torch", "onnx_fp32", "onnx_int8"):
        for b in singles[:10]:
            run(backend, b)  # warm-up
        lat = []
        for b in singles:
            t0 = time.perf_counter()
            run(backend, b)
            lat.append(1000 * (time.perf_counter() - t0))
        oks, agree = [], []
        for s in range(0, len(ds), 128):
            b = collate([ds[i] for i in range(s, min(len(ds), s + 128))])
            o = run(backend, b)
            c = step_correct(b, o["type"].argmax(-1), o["el"].argmax(-1), o["arg"].argmax(-1), o["dir"].argmax(-1))
            oks.append(c["step"].numpy())
            if backend != "torch":
                ref = run("torch", b)
                agree.append(((o["type"].argmax(-1) == ref["type"].argmax(-1)) &
                              (o["el"].argmax(-1) == ref["el"].argmax(-1))).numpy())
        size = None
        if backend != "torch":
            size = Path(onnx_fp32 if backend == "onnx_fp32" else onnx_int8).stat().st_size / 1e6
        else:
            size = sum(p.numel() * 4 for p in policy.parameters()) / 1e6
        report[backend] = {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
                           "mean_ms": float(np.mean(lat)), "step_acc": float(np.concatenate(oks).mean()),
                           "agreement_with_torch": float(np.concatenate(agree).mean()) if agree else 1.0,
                           "size_mb": size}
    report["threads"] = torch.get_num_threads()
    if out_md:
        lines = ["# Deployment benchmark (CPU, batch 1)", "",
                 f"torch threads: {report['threads']} · test steps: {len(ds)}", "",
                 "| backend | p50 ms | p95 ms | size MB | test step acc | argmax agreement vs torch |",
                 "|---|---|---|---|---|---|"]
        for k in ("torch", "onnx_fp32", "onnx_int8"):
            r = report[k]
            lines.append(f"| {k} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['size_mb']:.1f} | "
                         f"{100 * r['step_acc']:.1f}% | {100 * r['agreement_with_torch']:.1f}% |")
        lines += ["", "Latency covers the policy forward pass only (features already encoded). "
                      "Encoder cost is reported separately by the API (`latency_ms.encode`)."]
        Path(out_md).write_text("\n".join(lines) + "\n")
        Path(out_md).with_suffix(".json").write_text(json.dumps(report, indent=1))
    return report
