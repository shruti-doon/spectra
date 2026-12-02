"""Writes notebooks/error_analysis.ipynb (kept as code so it diffs cleanly)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# Error analysis\nGroups every wrong test step of the trained policy into a failure type, then slices "
       "by task family, device, step index and number of candidates. Gold box = green, prediction = red.\n\n"
       "Run `make train ENC=clip` first (or change `ENC`)."),
    code("import os, sys\nos.chdir('..') if os.path.basename(os.getcwd()) == 'notebooks' else None\n"
         "import matplotlib.pyplot as plt, pandas as pd\n"
         "from sdlite.inference import load_bundle\nfrom sdlite.dataset import CacheSplit\n"
         "from sdlite import analysis as A\n"
         "ENC = os.environ.get('ENC', 'clip')\n"
         "policy, wm, value, meta = load_bundle(f'artifacts/synth_{ENC}')\n"
         "test = CacheSplit(f'cache/synth_{ENC}/test')\n"
         "df = A.failure_table(policy, test)\nprint(f'step accuracy {df.correct.mean():.3f} on {len(df)} steps')"),
    md("## 1. What kind of mistakes?"),
    code("counts = A.failure_counts(df)\nax = counts.plot.barh(figsize=(8, 4)); ax.invert_yaxis(); "
         "ax.set_xlabel('# wrong steps'); plt.tight_layout(); counts"),
    md("## 2. Action-type confusion"),
    code("A.confusion(df)"),
    md("## 3. Where does it fail? (family, device, step index, page size)"),
    code("A.accuracy_by(df, 'family')"),
    code("A.accuracy_by(df, 'device')"),
    code("A.accuracy_by(df, 'step')"),
    code("df['el_bucket'] = pd.cut(df.n_elements, [0, 5, 10, 20, 40, 200])\nA.accuracy_by(df, 'el_bucket')"),
    md("## 4. Look at failures"),
    code("bad = df[~df.correct].sample(min(8, (~df.correct).sum()), random_state=0)\n"
         "fig, axes = plt.subplots(2, 4, figsize=(16, 9))\n"
         "for ax, (_, r) in zip(axes.flat, bad.iterrows()):\n"
         "    ax.imshow(A.render_failure(r, meta['data_dir'])); ax.axis('off')\n"
         "    ax.set_title(f\"{r.goal[:38]}\\n{r.kind[:45]}\", fontsize=8)\nplt.tight_layout()"),
    code("bad[['goal', 'kind', 'gold_type', 'pred_type', 'gold_el', 'pred_el', 'gold_arg', 'pred_arg']]"),
    md("## 5. World model: does it beat copying the current screen?"),
    code("import json; s = json.load(open(f'artifacts/synth_{ENC}/summary.json'))\n"
         "pd.Series(s.get('world_model_test', {}))"),
]
nbf.write(nb, "notebooks/error_analysis.ipynb")
print("wrote notebooks/error_analysis.ipynb")
