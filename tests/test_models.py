import numpy as np
import pytest
import torch

from sdlite.dataset import StepDataset, collate
from sdlite.evaluate import evaluate_policy, evaluate_world_model, step_correct
from sdlite.models.policy import Policy
from sdlite.models.ranker import CandidateRanker, cosine_scores, recall_at_k
from sdlite.models.world_model import ValueHead, WMConfig, WorldModel, action_inputs
from sdlite.rerank import oracle_at_k, rerank_eval, top_k_actions
from sdlite.schema import ACTION2ID, DEVICE_ACTIONS
from sdlite.train import mixture_weights, policy_config, random_wrong_action, value_batch


def batch(split, n=16):
    ds = StepDataset(split, split.indices())
    return collate([ds[i] for i in range(min(n, len(ds)))])


@pytest.mark.parametrize("unify", ["shared", "per_device", "arg_tokens"])
@pytest.mark.parametrize("output", ["element", "coord"])
def test_policy_forward_backward(splits, unify, output):
    tr = splits[0]
    b = batch(tr)
    m = Policy(policy_config(tr, {"unify": unify, "output": output, "d_model": 64, "n_layers": 1,
                                  "use_grid": True, "wm_aux_weight": 0.5}))
    out = m(b)
    B, n_el = b["el_txt"].shape[:2]
    assert out["type"].shape == (B, 9) and out["el"].shape == (B, n_el + 1)
    assert out["arg"].shape == b["arg_txt"].shape[:2] and out["coord"].shape == (B, 2)
    loss, logs = m.loss(b, out)
    loss.backward()
    assert torch.isfinite(loss) and "wm" in logs
    assert all(p.grad is not None for n, p in m.named_parameters() if n.startswith("encoder"))


def test_padding_does_not_change_scores(splits):
    tr = splits[0]
    m = Policy(policy_config(tr, {"d_model": 64, "n_layers": 1})).eval()
    ds = StepDataset(tr, tr.indices())
    one = collate([ds[0]])
    many = collate([ds[i] for i in range(8)])  # item 0 padded to the batch max
    with torch.no_grad():
        a, b = m(one), m(many)
    n = one["el_txt"].shape[1]
    assert torch.allclose(a["type"][0], b["type"][0], atol=1e-4)
    assert torch.allclose(a["el"][0, :n], b["el"][0, :n], atol=1e-4)


def test_per_device_head_masks_foreign_actions(splits):
    tr = splits[0]
    b = batch(tr, 32)
    m = Policy(policy_config(tr, {"unify": "per_device", "d_model": 64, "n_layers": 1})).eval()
    with torch.no_grad():
        pred = m(b)["type"].argmax(-1)
    for p, d in zip(pred.tolist(), b["device"].tolist()):
        assert p in [ACTION2ID[a] for a in DEVICE_ACTIONS[["phone", "web"][d]]]


def test_text_only_policy_has_no_image_params(splits):
    tr = splits[0]
    m = Policy(policy_config(tr, {"use_screen": False, "use_crops": False, "d_model": 64, "n_layers": 1}))
    assert not hasattr(m, "screen_proj") and not hasattr(m, "el_img_proj")
    m(batch(tr))


def test_step_correct_handcrafted(splits):
    b = batch(splits[0], 8)
    n_el = b["el_txt"].shape[1]
    gold_el = torch.where(b["target"] >= 0, b["target"], torch.full_like(b["target"], n_el))
    c = step_correct(b, b["act_type"], gold_el, b["arg_idx"].clamp(min=0), b["direction"].clamp(min=0))
    reachable = (b["arg_idx"] >= 0) | ~c["needs_text"]
    assert torch.equal(c["step"], reachable)
    wrong = step_correct(b, (b["act_type"] + 1) % 9, gold_el, b["arg_idx"], b["direction"])
    assert not wrong["step"].any()


def test_world_model_starts_as_copy_and_ranks(splits):
    tr, va, _ = splits
    wm = WorldModel(WMConfig(text_dim=384, image_dim=256, d_model=64)).eval()
    b = batch(tr)
    a = action_inputs(b, b["act_type"], b["target"], b["arg_idx"], b["direction"])
    assert torch.allclose(wm(b["screen"], **a), b["screen"])  # zero-init residual = copy baseline
    m = evaluate_world_model(wm, va, np.nonzero(np.asarray(va.has_next))[0])
    assert abs(m["top1"] - m["copy_top1"]) < 1e-6


def test_value_batch_and_wrong_actions(splits):
    tr = splits[0]
    b = batch(tr, 32)
    gen = torch.Generator().manual_seed(0)
    t, tgt, arg, d = random_wrong_action(b, gen)
    multi = b["el_mask"].sum(1) > 1
    assert not torch.any((tgt == b["target"]) & multi & (t == b["act_type"]))
    wm = WorldModel(WMConfig(text_dim=384, image_dim=256, d_model=64)).eval()
    g, zn, zx, dev, y = value_batch(b, wm, gen)
    assert len(g) == len(zn) == len(zx) == len(y) and set(y.unique().tolist()) <= {0.0, 1.0}
    v = ValueHead(384, 256)
    assert v(g, zn, zx, dev).shape == y.shape


def test_top_k_actions_sorted_and_k1_is_greedy(splits):
    tr = splits[0]
    b = batch(tr)
    m = Policy(policy_config(tr, {"d_model": 64, "n_layers": 1})).eval()
    with torch.no_grad():
        out = m(b)
    c = top_k_actions(out, 5)
    assert c["type"].shape == (len(b["instr"]), 5)
    assert torch.all(c["logp"][:, :-1] >= c["logp"][:, 1:] - 1e-6)
    c1 = top_k_actions(out, 1)
    assert torch.equal(c1["el"][:, 0], c["el"][:, 0])


def test_rerank_and_oracle(bundle, splits):
    from sdlite.inference import load_bundle

    pol, wm, val, _ = load_bundle(bundle)
    te = splits[2]
    idx = te.indices()
    m1 = rerank_eval(pol, wm, val, te, idx, K=1, beta=0.0)
    greedy = evaluate_policy(pol, te, idx)
    assert abs(m1["step_acc"] - greedy["step_acc"]) < 0.05  # K=1 ≈ greedy (greedy may pick arg for non-text)
    o1, o3 = oracle_at_k(pol, te, idx, 1), oracle_at_k(pol, te, idx, 3)
    assert o3 >= o1
    m3 = rerank_eval(pol, wm, val, te, idx, K=3, beta=1.0)
    assert m3["latency_ms_per_step"] > 0 and m3["step_acc"] <= o3 + 1e-9


def test_ranker_and_recall(splits):
    tr = splits[0]
    b = batch(tr, 32)
    r = CandidateRanker(384, 256, d=32)
    s = r(b)
    assert s.shape == b["el_mask"].shape
    rec = recall_at_k(cosine_scores(b), b, ks=(1, 50))
    assert rec["R@50"].mean() == 1.0  # synthetic pages have < 50 candidates


def test_mixture_weights(splits):
    tr = splits[0]
    idx = tr.indices()
    w = mixture_weights(tr, idx, 0.75)
    dev = tr.labels["device"][idx]
    assert np.isclose(w[dev == 0].sum(), 0.75) and np.isclose(w[dev == 1].sum(), 0.25)


def test_failure_table(bundle, splits):
    from sdlite.analysis import confusion, failure_counts, failure_table
    from sdlite.inference import load_bundle

    pol, _, _, _ = load_bundle(bundle)
    df = failure_table(pol, splits[2])
    assert len(df) == len(splits[2].indices())
    assert set(df[df.correct].kind) <= {"correct"}
    assert (df.kind == "correct").sum() == df.correct.sum()
    failure_counts(df); confusion(df)
