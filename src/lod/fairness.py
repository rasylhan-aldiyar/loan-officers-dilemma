"""Stage 3: group fairness metrics with bootstrap CIs, reweighing, per-group thresholds."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Convention: prediction 1 = "approve" (predicted good credit). The favourable outcome is approval.


def group_rates(y, yhat, g) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "yhat": yhat, "g": g})
    out = {}
    for k, s in d.groupby("g"):
        out[k] = {
            "n": len(s),
            "selection_rate": s.yhat.mean(),                                   # P(approve | g)
            "tpr": s.loc[s.y == 1, "yhat"].mean() if (s.y == 1).any() else np.nan,  # good applicants approved
            "fpr": s.loc[s.y == 0, "yhat"].mean() if (s.y == 0).any() else np.nan,  # bad applicants approved
            "accuracy": (s.y == s.yhat).mean(),
        }
    return pd.DataFrame(out).T


def _rates(y, yhat, g):
    """Fast numpy version: per-group selection rate, TPR and FPR."""
    y, yhat, g = np.asarray(y), np.asarray(yhat), np.asarray(g)
    sel, tpr, fpr = [], [], []
    for k in np.unique(g):
        m = g == k
        sel.append(yhat[m].mean())
        pos, neg = m & (y == 1), m & (y == 0)
        tpr.append(yhat[pos].mean() if pos.any() else np.nan)
        fpr.append(yhat[neg].mean() if neg.any() else np.nan)
    return np.array(sel), np.array(tpr), np.array(fpr)


def demographic_parity_diff(y, yhat, g) -> float:
    sel, _, _ = _rates(y, yhat, g)
    return float(sel.max() - sel.min())


def disparate_impact_ratio(y, yhat, g) -> float:
    sel, _, _ = _rates(y, yhat, g)
    return float(sel.min() / sel.max())


def equalized_odds_diff(y, yhat, g) -> float:
    _, tpr, fpr = _rates(y, yhat, g)
    return float(max(np.nanmax(tpr) - np.nanmin(tpr), np.nanmax(fpr) - np.nanmin(fpr)))


METRICS = {"dp_diff": demographic_parity_diff, "di_ratio": disparate_impact_ratio,
           "eo_diff": equalized_odds_diff}


def bootstrap_ci(metric, y, yhat, g, n_boot=1000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    y, yhat, g = map(np.asarray, (y, yhat, g))
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(g[i])) < len(np.unique(g)):
            continue
        vals.append(metric(y[i], yhat[i], g[i]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(metric(y, yhat, g)), float(lo), float(hi)


def reweighing_weights(y, g, strength: float = 1.0) -> np.ndarray:
    """Kamiran & Calders (2012): w(g, y) = P(g) P(y) / P(g, y), blended with uniform weights."""
    d = pd.DataFrame({"y": y, "g": g})
    pg = d.g.value_counts(normalize=True); py = d.y.value_counts(normalize=True)
    pgy = d.groupby(["g", "y"]).size() / len(d)
    w = np.array([pg[a] * py[b] / pgy[(a, b)] for a, b in zip(d.g, d.y)])
    return (1 - strength) + strength * w


def apply_group_thresholds(p, g, thresholds: dict, default=0.5) -> np.ndarray:
    t = np.array([thresholds.get(k, default) for k in g])
    return (np.asarray(p) >= t).astype(int)
