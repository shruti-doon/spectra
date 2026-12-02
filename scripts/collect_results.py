"""Paste results/<run>/*.md into README.md between the RESULTS markers."""
import sys
from pathlib import Path

run = sys.argv[1] if len(sys.argv) > 1 else "synth_clip"
root = Path("results") / run
order = ["exp1_output", "exp2_unify", "exp3_wm_aux", "exp4_rerank", "exp5_mixture", "exp6_encoder",
         "exp7_ranker", "deployment"]
parts = [f"Synthetic phone + web data (`data/synth`, 1,200 episodes), run `{run}`. "
         f"Raw numbers per seed: `results/{run}/*.json`, per-run records: `runs/`.\n"]
for name in order:
    p = root / f"{name}.md"
    if p.exists():
        body = p.read_text().strip().replace("\n# ", "\n### ")
        parts.append(body.replace("# ", "### ", 1))
    else:
        parts.append(f"### {name}\n\n_not run yet_")
block = "<!-- RESULTS:START -->\n" + "\n\n".join(parts) + "\n<!-- RESULTS:END -->"
readme = Path("README.md").read_text()
if "RESULTS_PLACEHOLDER" in readme:
    readme = readme.replace("RESULTS_PLACEHOLDER", block)
else:
    a, b = readme.index("<!-- RESULTS:START -->"), readme.index("<!-- RESULTS:END -->") + len("<!-- RESULTS:END -->")
    readme = readme[:a] + block + readme[b:]
Path("README.md").write_text(readme)
print("README results updated from", root)
