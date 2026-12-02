import os

import pytest
import torch

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
torch.set_num_threads(2)


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    from sdlite.data.synth import generate

    d = tmp_path_factory.mktemp("synth")
    generate(d, n_phone=50, n_web=40, seed=123, fail_rate=0.2)
    return d


@pytest.fixture(scope="session")
def cache_dir(synth_dir, tmp_path_factory):
    from sdlite.cache import build_cache
    from sdlite.data.io import load_episodes

    out = tmp_path_factory.mktemp("cache")
    build_cache(load_episodes(synth_dir / "episodes.jsonl"), synth_dir, out, "hash", "hash", grid=2,
                max_elements=30, val_frac=0.2, test_frac=0.2)
    return out


@pytest.fixture(scope="session")
def splits(cache_dir):
    from sdlite.dataset import CacheSplit

    return tuple(CacheSplit(cache_dir / s, load_grid=True) for s in ("train", "val", "test"))


@pytest.fixture(scope="session")
def tiny_train_cfg():
    return dict(batch_size=32, lr=2e-3, weight_decay=0.0, warmup=5, max_steps=30, patience=10, n_evals=2,
                wm_steps=30, value_steps=20, epochs=1)


@pytest.fixture(scope="session")
def bundle(splits, tiny_train_cfg, tmp_path_factory):
    from sdlite.inference import save_bundle
    from sdlite.train import policy_config, train_policy, train_value, train_world_model

    tr, va, _ = splits
    quiet = lambda *a, **k: None
    pol, _ = train_policy(tr, va, policy_config(tr, {"d_model": 64, "n_layers": 1}), tiny_train_cfg, log=quiet)
    wm, _ = train_world_model(tr, va, tiny_train_cfg, d_model=64, log=quiet)
    val, _ = train_value(tr, va, wm, tiny_train_cfg, log=quiet)
    out = tmp_path_factory.mktemp("bundle")
    save_bundle(out, pol, wm, val, tr.meta, {"beta": 1.0})
    return out
