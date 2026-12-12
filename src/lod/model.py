"""Training, saving, loading and scoring of the deployed credit model bundle."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import FEATURES, MODELS
from .data import make_preprocessor

THRESHOLD = 0.5


def build_scorer(C: float = 1.0) -> Pipeline:
    return Pipeline([("pre", make_preprocessor()), ("clf", LogisticRegression(max_iter=3000, C=C))])


def build_segmenter(k: int = 4, seed: int = 0) -> Pipeline:
    return Pipeline([("pre", make_preprocessor()), ("pca", PCA(0.8, svd_solver="full", random_state=seed)),
                     ("km", KMeans(k, n_init=10, random_state=seed))])


def name_segments(df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Rule-based names so they are reproducible (see Stage 1 profiles)."""
    g = df.assign(seg=labels).groupby("seg")
    names = {}
    names[int(g.amount.median().idxmax())] = "Big-ticket long loans"
    rest = g.age.median().drop(list(names)); names[int(rest.idxmax())] = "Settled seniors"
    rest = g.people_liable.mean().drop(list(names)); names[int(rest.idxmax())] = "Family breadwinners"
    for s in g.groups:
        names.setdefault(int(s), "Young starters")
    return names


def save_bundle(version: str, scorer, segmenter, seg_names, meta: dict, reference: pd.DataFrame) -> Path:
    path = MODELS / version
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scorer": scorer, "segmenter": segmenter, "segment_names": seg_names}, path / "model.joblib")
    json.dump(meta, open(path / "metadata.json", "w"), indent=2, default=float)
    reference.to_csv(path / "reference.csv", index=False)
    return path


class ModelBundle:
    def __init__(self, version: str, models_dir: Path = MODELS):
        self.version = version
        b = joblib.load(Path(models_dir) / version / "model.joblib")
        self.scorer, self.segmenter, self.segment_names = b["scorer"], b["segmenter"], b["segment_names"]
        self.meta = json.load(open(Path(models_dir) / version / "metadata.json"))
        self.threshold = float(self.meta.get("threshold", THRESHOLD))

    def predict(self, rows: list[dict]) -> list[dict]:
        X = pd.DataFrame(rows)[FEATURES]
        p = self.scorer.predict_proba(X)[:, 1]
        seg = self.segmenter.predict(X)
        return [{"probability_good": float(pi),
                 "decision": "approve" if pi >= self.threshold else "refer_to_human_review",
                 "threshold": self.threshold, "segment": int(si),
                 "segment_name": self.segment_names[int(si)], "model_version": self.version}
                for pi, si in zip(p, seg)]


def current_version(models_dir: Path = MODELS) -> str:
    return json.load(open(Path(models_dir) / "registry.json"))["current"]
