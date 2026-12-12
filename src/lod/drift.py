"""Stage 4: drift detection (PSI + Kolmogorov-Smirnov) and an economic-shock simulator."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_WARN, PSI_ALERT = 0.10, 0.25   # common credit-risk rule of thumb


def psi(ref, cur, bins: int = 10, categorical: bool = False, eps: float = 1e-4) -> float:
    """Population Stability Index: sum (p_cur - p_ref) * ln(p_cur / p_ref).
    Numeric features use quantile bins of the reference; categorical use categories."""
    ref, cur = pd.Series(ref), pd.Series(cur)
    if categorical:
        cats = sorted(set(ref.unique()) | set(cur.unique()))
        p = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        q = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        p = np.histogram(ref, edges)[0] / len(ref)
        q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def ks(ref, cur) -> tuple[float, float]:
    r = ks_2samp(np.asarray(ref, float), np.asarray(cur, float))
    return float(r.statistic), float(r.pvalue)


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame, numeric, categorical, alpha=0.01) -> pd.DataFrame:
    rows = []
    for c in numeric:
        stat, p = ks(ref[c], cur[c])
        rows.append({"feature": c, "type": "numeric", "psi": psi(ref[c], cur[c]), "ks_stat": stat, "ks_p": p})
    for c in categorical:
        rows.append({"feature": c, "type": "categorical", "psi": psi(ref[c], cur[c], categorical=True),
                     "ks_stat": np.nan, "ks_p": np.nan})
    r = pd.DataFrame(rows)
    n_tests = len(numeric)
    r["ks_drift"] = r.ks_p < alpha / n_tests              # Bonferroni over numeric features
    r["psi_level"] = np.select([r.psi >= PSI_ALERT, r.psi >= PSI_WARN], ["alert", "warn"], "ok")
    return r


def economic_shock(df: pd.DataFrame, severity: float, seed: int = 0, concept: bool = True) -> pd.DataFrame:
    """Simulate a recession applied to a batch of applicants.
    Covariate drift: larger and longer loans, more applicants with negative checking balance,
    shorter employment and no savings. Concept drift (optional): at the same features more loans go bad,
    especially for applicants with short employment."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    n = len(d)
    d["amount"] = (d["amount"] * (1 + 0.4 * severity * rng.uniform(0.5, 1.5, n))).round().astype(int)
    d["duration"] = np.clip(d["duration"] + np.round(12 * severity * rng.uniform(0, 1, n)), 4, 72).astype(int)
    m = rng.uniform(size=n) < 0.35 * severity
    d.loc[m, "status"] = "... < 0 DM"
    m = rng.uniform(size=n) < 0.30 * severity
    d.loc[m & d.employment_duration.isin(["1 <= ... < 4 years", "4 <= ... < 7 years"]), "employment_duration"] = "... < 1 year"
    m = rng.uniform(size=n) < 0.10 * severity
    d.loc[m, "employment_duration"] = "unemployed"
    m = rng.uniform(size=n) < 0.30 * severity
    d.loc[m, "savings"] = "... < 100 DM"
    if concept and "credit_risk" in d:
        short = d.employment_duration.isin(["unemployed", "... < 1 year"]).to_numpy()
        flip = (d.credit_risk.to_numpy() == 1) & (rng.uniform(size=n) < severity * np.where(short, 0.45, 0.15))
        d.loc[flip, "credit_risk"] = 0
    return d


def concept_only(df: pd.DataFrame, severity: float, seed: int = 0) -> pd.DataFrame:
    """Same applicants (no covariate drift), but the label relationship changes."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    flip = (d.credit_risk.to_numpy() == 1) & (rng.uniform(size=len(d)) < 0.35 * severity)
    d.loc[flip, "credit_risk"] = 0
    return d
