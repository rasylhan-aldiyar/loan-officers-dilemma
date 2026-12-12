"""Train and register model versions, tracked with MLflow (local file store ./mlruns;
view with: mlflow ui --backend-store-uri ./mlruns).

v1 = unaware logistic regression (no sex column, no mitigation)
v2 = same model trained with Kamiran-Calders reweighing on (sex, label), strength chosen in
     Stage 3 (results/stage3.json: selected_reweighing_strength)  <- deployed
Usage: python scripts/train.py            (trains v1 and v2, sets current = v2)
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from lod import fairness as F
from lod.config import FEATURES, GLOBAL_SEED, MODELS, ROOT
from lod.data import load
from lod.model import THRESHOLD, build_scorer, build_segmenter, name_segments, save_bundle

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
try:
    import mlflow
except ImportError:  # the API image does not need mlflow
    mlflow = None

df = load()
tr, te = train_test_split(df, test_size=0.2, stratify=df.credit_risk, random_state=GLOBAL_SEED)
ytr, yte = tr.credit_risk.to_numpy(), te.credit_risk.to_numpy()

segmenter = build_segmenter(4).fit(df[FEATURES])
seg_names = name_segments(df, segmenter.predict(df[FEATURES]))

if mlflow:
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("loan-officers-dilemma")

STRENGTH = json.load(open(ROOT / "results" / "stage3.json"))["selected_reweighing_strength"] \
    if (ROOT / "results" / "stage3.json").exists() else 2.0

for version, strength in [("v1", 0.0), ("v2", STRENGTH)]:
    w = np.clip(F.reweighing_weights(ytr, tr.sex.to_numpy(), strength), 0.05, None)
    scorer = build_scorer().fit(tr[FEATURES], ytr, clf__sample_weight=w)
    p = scorer.predict_proba(te[FEATURES])[:, 1]
    yhat = (p >= THRESHOLD).astype(int)
    g = te.sex.to_numpy()
    metrics = {"test_auc": roc_auc_score(yte, p), "test_accuracy": accuracy_score(yte, yhat),
               "test_dp_diff_sex": F.demographic_parity_diff(yte, yhat, g),
               "test_eo_diff_sex": F.equalized_odds_diff(yte, yhat, g),
               "test_dp_diff_age": F.demographic_parity_diff(yte, yhat, te.age_group.to_numpy())}
    meta = {"version": version, "model": "LogisticRegression(C=1) on one-hot + standardised features",
            "reweighing_strength": strength, "threshold": THRESHOLD, "features": FEATURES,
            "train_size": len(tr), "test_size": len(te), "seed": GLOBAL_SEED, "metrics": metrics,
            "segments": seg_names}
    save_bundle(version, scorer, segmenter, seg_names, meta, tr[FEATURES])
    print(version, {k: round(v, 4) for k, v in metrics.items()})
    if mlflow:
        with mlflow.start_run(run_name=version):
            mlflow.log_params({"version": version, "reweighing_strength": strength, "C": 1.0,
                               "threshold": THRESHOLD, "seed": GLOBAL_SEED})
            mlflow.log_metrics(metrics)
            mlflow.log_artifacts(str(MODELS / version), artifact_path="bundle")
            mlflow.set_tag("deploy_candidate", version == "v2")

registry = {"current": "v2", "previous": "v1", "history": ["v1", "v2"]}
json.dump(registry, open(MODELS / "registry.json", "w"), indent=2)
print("registry:", registry)
