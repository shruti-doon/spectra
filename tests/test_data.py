import json

import numpy as np
import pytest

from sdlite.data.io import load_episodes, split_episodes, split_of
from sdlite.schema import (ACTION2ID, DEVICE_ACTIONS, Action, Episode, argument_candidates,
                           match_argument, role_id)


def test_argument_candidates_cover_quoted_and_ngrams():
    c = argument_candidates("Send 'running late' to Alice", ["Type a message"])
    assert "running late" in c
    assert match_argument("Running Late", c) >= 0
    assert match_argument("Alice", c) >= 0
    assert match_argument("Type a message", c) >= 0
    assert match_argument("not there", c) == -1
    assert match_argument(None, c) == -1


def test_action_validation():
    with pytest.raises(ValueError):
        Action(type="teleport")
    with pytest.raises(ValueError):
        Action(type="scroll", direction="sideways")


def test_role_normalisation():
    assert role_id("android.widget.Button") == role_id("button")
    assert role_id("EditText") == role_id("input")
    assert role_id(None) == 0


def test_split_is_deterministic():
    assert split_of("ep-1", 0.1, 0.15) == split_of("ep-1", 0.1, 0.15)
    ids = [f"e{i}" for i in range(2000)]
    frac_test = np.mean([split_of(i, 0.1, 0.15) == "test" for i in ids])
    assert 0.11 < frac_test < 0.19


def test_synth_episodes_are_valid(synth_dir):
    eps = load_episodes(synth_dir / "episodes.jsonl")
    assert len(eps) == 90
    assert any(not e.success for e in eps), "failure injection should produce failed episodes"
    n_text, n_text_covered = 0, 0
    for ep in eps:
        assert ep.final_screenshot and (synth_dir / ep.final_screenshot).exists()
        for st in ep.steps:
            assert (synth_dir / st.screenshot).exists()
            assert st.action.type in DEVICE_ACTIONS[ep.device]
            assert -1 <= st.action.target < len(st.elements)
            for e in st.elements:
                x1, y1, x2, y2 = e.bbox
                assert 0 <= x1 <= x2 <= 1 and 0 <= y1 <= y2 <= 1
            if st.action.type in ("click", "long_press") and st.is_expert:
                assert st.action.target >= 0
            if st.action.type == "scroll":
                assert st.action.direction == "down"
            if st.action.type in ("type", "select", "open_app"):
                n_text += 1
                cands = argument_candidates(ep.goal, [e.text for e in st.elements])
                n_text_covered += match_argument(st.action.text, cands) >= 0
        # failed episodes end on the injected (non-expert) action
        if not ep.success:
            assert not ep.steps[-1].is_expert
    assert n_text_covered / n_text > 0.95


def test_episode_roundtrip(synth_dir):
    ep = load_episodes(synth_dir / "episodes.jsonl", limit=1)[0]
    again = Episode.from_dict(json.loads(json.dumps(ep.to_dict())))
    assert again == ep


def test_split_respects_source_split(synth_dir):
    eps = load_episodes(synth_dir / "episodes.jsonl", limit=10)
    eps[0].meta["split"] = "test"
    assert eps[0] in split_episodes(eps)["test"]


def test_cache_layout(cache_dir, splits):
    tr, va, te = splits
    for s in splits:
        n = len(s)
        assert s.instr.shape == (n, 384) and s.screen.shape == (n, 256)
        assert s.grid.shape == (n, 4, 256)
        assert s.el_offsets[-1] == len(s.el_txt) == len(s.el_img) == len(s.el_box)
        assert s.arg_offsets[-1] == len(s.arg_txt)
        L = s.labels
        n_el = np.diff(s.el_offsets)
        assert np.all(L["target"] < n_el)
        assert np.all(n_el <= 30)
    # expert-only filter drops injected errors
    idx = tr.indices()
    assert np.all(tr.labels["is_expert"][idx] == 1)
    assert len(idx) < len(tr)
    assert tr.meta["data_hash"] and tr.meta["arg_coverage"] > 0.9
