# ScreenDreamer-Lite

A GUI agent + latent world model that trains **entirely on a CPU laptop**.
Frozen encoders run once and cache every screenshot / instruction / UI element
as embeddings; small models (≈1–2M parameters) then train on those caches in
minutes, which makes **5 seeds per experiment** affordable.

```
screenshot ─► CLIP/SigLIP (frozen) ─┐                        ┌─► action type
instruction ─► MiniLM (frozen) ─────┼─► cache (.npy, fp16) ─► policy ─┼─► target element (scored, not regressed)
UI elements ─► text + crop + box ───┘        (mmap)          transformer └─► text arg / scroll dir
                                                               │ top-K
                                  world model: (z_t, a) ─► ẑ_{t+1} ─► value head ─► rerank
```

## Contents

| Piece | Where |
|---|---|
| Common episode schema (phone + web, unified action space) | `src/sdlite/schema.py` |
| **SynthGUI**: procedural phone + web environment (offline dev / tests) | `src/sdlite/data/synth.py` |
| Mind2Web adapter (streams `osunlp/Multimodal-Mind2Web`, no full download) | `src/sdlite/data/mind2web.py` |
| AndroidControl adapter (TFRecords + accessibility forest) | `src/sdlite/data/androidcontrol.py` |
| Frozen encoders: CLIP ViT-B/32, SigLIP-base, MiniLM, hash (offline) | `src/sdlite/encoders.py` |
| Encode-once cache: fp16 memory-mapped arrays, data hash | `src/sdlite/cache.py` |
| Policy (element scoring / coordinate regression, 3 unification variants) | `src/sdlite/models/policy.py` |
| World model, value head, action encoder | `src/sdlite/models/world_model.py` |
| Mind2Web-style candidate ranker (exp 7) | `src/sdlite/models/ranker.py` |
| Training / evaluation / reranking | `train.py`, `evaluate.py`, `rerank.py` |
| The 7 experiments × seeds, aggregated with 95% CIs | `src/sdlite/experiments.py` |
| Tracking: git commit + data hash per run, MLflow + JSON | `src/sdlite/tracking.py` |
| ONNX export, int8 quantisation, latency benchmark | `src/sdlite/export.py` |
| FastAPI service, Gradio demo, Dockerfile | `src/sdlite/serve/`, `Dockerfile` |
| Error-analysis notebook | `notebooks/error_analysis.ipynb` (+ `src/sdlite/analysis.py`) |
| Tests (30, ~1 min, offline) | `tests/` |

## Quick start

```bash
make setup                 # uv venv (Python 3.12) + CPU torch + extras
make test                  # offline: synthetic data + hash encoders
```

End-to-end with real encoders (CLIP ViT-B/32 + MiniLM, downloaded once to `.hf_cache/`):

```bash
make data                  # 1,200 synthetic episodes (600 phone, 600 web)  ~20 s
make cache ENC=clip        # encode once                                    ~35 min on 2 cores
make train ENC=clip        # policy + world model + value head              ~10 min
make export ENC=clip       # ONNX fp32 + int8 + latency benchmark
make experiments ENC=clip  # all 7 experiments x 5 seeds
make demo ENC=clip         # Gradio on http://127.0.0.1:7860
make serve ENC=clip        # FastAPI on http://127.0.0.1:8000 (int8 ONNX policy)
make mlflow                # browse runs
```

Everything is a Hydra override away, e.g.
`python -m sdlite.main cmd=train model.unify=arg_tokens model.wm_aux_weight=0.5 seed=3`.
Fully offline run without any download: replace `ENC=clip` by `ENC=hash`.

> **Hugging Face cache.** If `~/.cache/huggingface` points somewhere unwritable
> (e.g. an unmounted drive), the Makefile already sets `HF_HOME=$(pwd)/.hf_cache`.

### Real data

```bash
# Mind2Web: streams only the rows it needs (no raw_html), ~1k episodes per split
python -m sdlite.main cmd=generate data=mind2web
python -m sdlite.main cmd=cache    data=mind2web encoder=clip

# AndroidControl: download 1–2 TFRecord shards + splits.json from
#   https://storage.googleapis.com/gresearch/android_control/  into data/raw/android_control/
pip install tensorflow-cpu android_env
python -m sdlite.main cmd=generate data=androidcontrol
python -m sdlite.main cmd=cache    data=androidcontrol encoder=clip

# phone + web from real data
python -m sdlite.main cmd=generate data=mixed && python -m sdlite.main cmd=cache data=mixed encoder=clip
```

## Design notes

**Why element scoring.** The policy never regresses raw pixels. Every candidate
element (accessibility node / DOM candidate) is a token built from its text
embedding, its crop's image embedding, a Fourier box embedding and its role; the
policy scores candidates against a query token, plus a learned "no element"
slot for back / home / wait / open_app. Experiment 1 tests this against
coordinate regression with identical inputs.

**Text arguments without a decoder.** A 1M-parameter model can't generate
text, so the argument of `type` / `select` / `open_app` is *selected* from
candidates: quoted spans and n-grams of the instruction, plus visible element
texts. If the gold string is not a candidate, the step counts as wrong.
Coverage is reported in each cache's `meta.json`, not hidden.

**Unified action space** (`schema.py`): click, long_press, type, scroll,
navigate_back, navigate_home, open_app, wait, select. Phone and web each use a
subset. The three unification variants (exp 2):

| variant | how the model knows the device |
|---|---|
| (a) `shared` | one schema, one set of heads, a device token |
| (b) `per_device` | shared trunk, a separate head (and action vocabulary) per device |
| (c) `arg_tokens` | one query token per action argument (type / target / text / dir) = learned argument-type embedding + device embedding |

**World model.** `(z_t, action) → ẑ_{t+1}` in the frozen image-embedding
space, residual and zero-initialised, so training *starts* as the "nothing
changes" baseline. Trained with in-batch InfoNCE; labels are free because
consecutive screenshots give them. Evaluation always reports that copy
baseline next to the model.

**Value head and reranking.** `V(goal, z_t, ẑ_{t+1})` is trained with
positives = the gold action's (real or imagined) next screen, and negatives =
imagined next screens of counterfactual wrong actions, real next screens after
injected errors (failed episodes), and real next screens paired with another
episode's goal. At inference the policy proposes its top-K complete actions;
each one is scored `log π(a) + β · log σ(V)`, with β tuned on validation per K.

**SynthGUI** exists so the whole stack can be developed, tested and
benchmarked offline in minutes. It is not a toy, though: there are multi-screen
tasks, scrolling, loading screens and context menus. Some information exists
only in pixels: switch and checkbox state, and icon-only buttons described by
colour + shape. 15% of episodes have an injected wrong action and are marked
failed. These properties are what let exp 6 ("does the screenshot help?") come
out with a real answer.

**Laptop constraints.** Caches are fp16 `np.memmap`s. Duplicate element crops
are encoded once (≈55% saved). Screenshots are letterboxed before CLIP/SigLIP
because the default centre-crop would cut the header and bottom bar off phone
screens. On this machine (2 physical cores, 8 GB RAM, already swapping),
everything ran in < 2 GB RSS.

## Results

RESULTS_PLACEHOLDER

## Reproducibility

* Hydra configs in `configs/`; every run is stored as JSON in `runs/<experiment>/`
  with git commit, dirty flag, data hash, full config and metrics, and also
  logged to MLflow (`sqlite:///mlflow.db`).
* Splits are hash-based on episode id, so they are stable across machines and
  dataset orderings. Source-provided splits (Mind2Web test sets) are respected.
* All randomness goes through `set_seed(seed)` and seeded generators /
  samplers.

## Honest gaps

* **No VLM fine-tuning.** The backbone stays frozen; the natural next step is a
  LoRA run of a small VLM (e.g. on Kaggle's free GPU) on the same normalised
  episodes.
* Synthetic results show the method works and the code is correct; they are not
  real-world numbers. The Mind2Web and AndroidControl adapters exist for the
  real numbers. The Mind2Web field layout was checked against the live dataset;
  the AndroidControl converter has not been run (it needs TensorFlow and the
  shards).
* Without an accessibility tree / DOM, the API falls back to a coarse tile grid
  of candidates. It works, but it is a crude stand-in for an element detector.
