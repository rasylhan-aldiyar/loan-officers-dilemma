"""Builds the five stage notebooks in notebooks/ (each one re-runs or loads its stage script)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

STAGES = [
    ("01_stage1_clustering", "Stage 1 — Customer segmentation", "stage1_clustering.py",
     ["stage1_eda.png", "stage1_correlation.png", "stage1_k_selection.png", "stage1_projections.png", "stage1_null_model.png"],
     ["stage1.json", "stage1_profiles.csv"]),
    ("02_stage2_generative", "Stage 2 — Synthetic minority cases: CVAE, cWGAN-GP vs SMOTE", "stage2_generative.py",
     ["stage2_oversampling.png", "stage2_beta_sweep.png", "stage2_latent.png", "stage2_interpolation.png", "stage2_training.png"],
     ["stage2.json"]),
    ("03_stage3_fairness", "Stage 3 — Fairness audit: does removing the gender column remove gender?", "stage3_fairness.py",
     ["stage3_group_rates.png", "stage3_proxies.png", "stage3_tradeoff.png"], ["stage3.json"]),
    ("04_stage4_mlops", "Stage 4 — Training, registry and drift simulation", "train.py",
     ["stage4_drift.png"], ["stage4_drift.json"]),
]

for name, title, script, figs, res in STAGES:
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(f"# {title}\n\nProject 5 — *The Loan Officer's Dilemma*. "
                                      f"All logic lives in `scripts/{script}` and `src/lod/`; this notebook runs it and shows the outputs.\n\n"
                                      "Set `RECOMPUTE = True` to regenerate every number and figure from the raw data "
                                      "(fixed seeds; Stage 2 takes ~10 min on 2 CPU cores)."),
             nbf.v4.new_code_cell("import json, os, sys\nfrom pathlib import Path\nimport pandas as pd\n"
                                  "from IPython.display import Image, display\n"
                                  "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
                                  "os.chdir(ROOT)\nRECOMPUTE = False")]
    run = f"!{{sys.executable}} scripts/{script}"
    if script == "train.py":
        run += "\n    !{sys.executable} scripts/stage4_drift.py"
    cells.append(nbf.v4.new_code_cell(f"if RECOMPUTE:\n    {run}"))
    if script == "train.py":
        cells.append(nbf.v4.new_code_cell("for v in ['v1', 'v2']:\n    print(v, json.load(open(f'models/{v}/metadata.json'))['metrics'])\n"
                                          "print(json.load(open('models/registry.json')))"))
        cells.append(nbf.v4.new_code_cell("pd.read_csv('results/stage4_drift_detail_sev1.csv').round(3)"))
    for r in res:
        if r.endswith(".csv"):
            cells.append(nbf.v4.new_code_cell(f"pd.read_csv('results/{r}').T"))
        else:
            cells.append(nbf.v4.new_code_cell(
                f"res = json.load(open('results/{r}'))\nfor k, v in res.items():\n"
                "    print('==', k); print(v if isinstance(v, str) else json.dumps(v, indent=1, default=str)[:3000])"))
    for f in figs:
        cells.append(nbf.v4.new_code_cell(f"display(Image('figures/{f}'))"))
    nb.cells = cells
    nbf.write(nb, NB / f"{name}.ipynb")
print("notebooks written")
