"""Run tracking: git commit + data hash + config + metrics, to MLflow and to JSON.

The JSON records under ``runs/`` are the source of truth for aggregation
(always written); MLflow (local file store) is a convenience UI on top.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any


def git_info() -> dict[str, Any]:
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return ""
    commit = run("git", "rev-parse", "HEAD") or "uncommitted"
    dirty = bool(run("git", "status", "--porcelain", "--untracked-files=no"))
    return {"git_commit": commit, "git_dirty": dirty}


def _flat(d: dict, prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            out[key] = v
    return out


class Tracker:
    def __init__(self, runs_dir: str | Path = "runs", mlflow_uri: str | None = None,
                 experiment: str = "screendreamer-lite", enabled: bool = True):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.git = git_info()
        self.mlflow = None
        if enabled and mlflow_uri:
            try:
                os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
                import mlflow

                mlflow.set_tracking_uri(mlflow_uri)
                mlflow.set_experiment(experiment)
                self.mlflow = mlflow
            except Exception as e:  # tracking must never break training
                print(f"[tracking] MLflow disabled: {e}")

    def log_run(self, name: str, group: str, params: dict, metrics: dict, data_hash: str,
                extra: dict | None = None) -> dict:
        rec = {"id": uuid.uuid4().hex[:10], "name": name, "group": group, "time": time.time(),
               **self.git, "data_hash": data_hash, "params": params, "metrics": metrics,
               **(extra or {})}
        out = self.runs_dir / group
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f"{name}_{rec['id']}.json", "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
        if self.mlflow is not None:
            try:
                with self.mlflow.start_run(run_name=name):
                    self.mlflow.set_tags({"group": group, "data_hash": data_hash, **self.git})
                    self.mlflow.log_params({k: str(v)[:250] for k, v in _flat(params).items()})
                    self.mlflow.log_metrics({k: float(v) for k, v in _flat(metrics).items()
                                             if isinstance(v, (int, float)) and v == v})
            except Exception as e:
                print(f"[tracking] MLflow log failed: {e}")
        return rec
