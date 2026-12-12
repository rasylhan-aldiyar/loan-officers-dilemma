import numpy as np
import pandas as pd
from typing import get_args

from lod import drift, fairness
from lod.config import CATEGORICAL
from lod.data import load
from lod.schema import Applicant


def test_data_shape_and_label_fix():
    df = load()
    assert df.shape[0] == 1000 and df.credit_risk.mean() == 0.7
    assert (df.purpose == "radio/television").sum() == 280     # Statlog A43
    assert "personal_status_sex" not in Applicant.model_fields


def test_schema_covers_every_category_in_data():
    df = load()
    for c in CATEGORICAL:
        allowed = set(get_args(Applicant.model_fields[c].annotation))
        assert set(df[c].unique()) <= allowed, c


def test_psi_is_zero_for_identical_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert drift.psi(a, a) < 1e-9
    assert drift.psi(a, a + 1.0) > drift.PSI_ALERT


def test_ks_detects_shift_but_not_noise():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=2000), rng.normal(size=2000)
    assert drift.ks(a, b)[1] > 0.01
    assert drift.ks(a, b + 0.5)[1] < 1e-6


def test_economic_shock_raises_drift():
    df = load()
    rep0 = drift.drift_report(df, drift.economic_shock(df, 0.0), ["amount", "duration"], ["status"])
    rep1 = drift.drift_report(df, drift.economic_shock(df, 1.0), ["amount", "duration"], ["status"])
    assert rep1.psi.max() > drift.PSI_ALERT > rep0.psi.max()


def test_reweighing_makes_label_independent_of_group():
    rng = np.random.default_rng(0)
    g = rng.choice(["a", "b"], 4000)
    y = (rng.uniform(size=4000) < np.where(g == "a", 0.8, 0.5)).astype(int)
    w = fairness.reweighing_weights(y, g)
    rates = pd.Series(y * w).groupby(g).sum() / pd.Series(w).groupby(g).sum()
    assert abs(rates["a"] - rates["b"]) < 1e-9


def test_fairness_metrics_on_known_example():
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    yhat = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    g = np.array(["a"] * 4 + ["b"] * 4)
    assert fairness.demographic_parity_diff(y, yhat, g) == 0.5     # 0.75 vs 0.25
    assert fairness.equalized_odds_diff(y, yhat, g) == 0.5         # TPR 1.0 vs 0.5, FPR 0.5 vs 0
