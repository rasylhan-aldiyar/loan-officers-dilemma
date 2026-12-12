"""Stage 4 — drift simulation for an economic shock (PSI + KS). Writes results/stage4_drift.json
and figures/stage4_drift.png. Uses the deployed model (models/registry.json -> current)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from lod import drift as D
from lod.config import CATEGORICAL, FEATURES, FIGURES, GLOBAL_SEED, MODELS, NUMERIC, RESULTS
from lod.data import load
from lod.model import ModelBundle, current_version

bundle = ModelBundle(current_version())
ref = pd.read_csv(MODELS / bundle.version / "reference.csv")
for c in CATEGORICAL:
    ref[c] = ref[c].astype(str)
df = load()
_, hold = train_test_split(df, test_size=0.2, stratify=df.credit_risk, random_state=GLOBAL_SEED)
score_ref = bundle.scorer.predict_proba(ref[FEATURES])[:, 1]

SEV = [0.0, 0.25, 0.5, 0.75, 1.0]
REPS = 20
rows, detail = [], None
for scenario in ["economic_shock", "concept_only"]:
    for sev in SEV:
        for r in range(REPS):
            batch = hold.sample(1000, replace=True, random_state=r)   # a month of applications
            cur = D.economic_shock(batch, sev, seed=r) if scenario == "economic_shock" else D.concept_only(batch, sev, seed=r)
            rep = D.drift_report(ref, cur, NUMERIC, CATEGORICAL)
            p = bundle.scorer.predict_proba(cur[FEATURES])[:, 1]
            rows.append({"scenario": scenario, "severity": sev, "rep": r,
                         "max_psi": rep.psi.max(), "n_psi_alert": int((rep.psi_level == "alert").sum()),
                         "n_ks_drift": int(rep.ks_drift.sum()), "score_psi": D.psi(score_ref, p),
                         "auc": roc_auc_score(cur.credit_risk, p), "approval_rate": float((p >= bundle.threshold).mean()),
                         "bad_rate": float(1 - cur.credit_risk.mean())})
            if scenario == "economic_shock" and sev == 1.0 and r == 0:
                detail = rep
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "stage4_drift_runs.csv", index=False)
S = R.drop(columns="rep").groupby(["scenario", "severity"]).agg(["mean", "std"]).round(3)
print(S.to_string())
print(detail.round(4).to_string())
detail.to_csv(RESULTS / "stage4_drift_detail_sev1.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(16, 3.9))
for sc, mk in [("economic_shock", "o-"), ("concept_only", "s--")]:
    g = R[R.scenario == sc].groupby("severity")
    for a, c in zip(ax, ["max_psi", "score_psi", "auc"]):
        a.errorbar(g[c].mean().index, g[c].mean(), yerr=g[c].std(), fmt=mk, capsize=3, label=sc)
for a, t in zip(ax, ["max feature PSI", "PSI of model score", "ROC-AUC on the shifted batch"]):
    a.set_title(t); a.set_xlabel("shock severity"); a.legend()
for a in ax[:2]:
    a.axhline(D.PSI_WARN, color="orange", ls=":", label="warn 0.10"); a.axhline(D.PSI_ALERT, color="red", ls=":", label="alert 0.25")
plt.tight_layout(); plt.savefig(FIGURES / "stage4_drift.png", dpi=120); plt.close()

json.dump({"model_version": bundle.version, "summary": S.to_string(),
           "detail_severity_1": detail.round(4).to_dict(orient="records")},
          open(RESULTS / "stage4_drift.json", "w"), indent=2, default=float)
