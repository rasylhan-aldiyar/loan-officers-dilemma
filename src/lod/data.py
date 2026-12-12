"""Loading and preprocessing of the Statlog German Credit data."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL, DATA_RAW, FEATURES, NUMERIC, PROTECTED_SOURCE, TARGET

# The mirrored CSV has the 'purpose' labels shifted by one position relative to the
# Statlog documentation (A42..A410) and the A11 status labelled '< 100 DM'.
# The mapping below restores the Statlog labels; it was derived by matching category counts
# with the documented UCI frequencies (see data/README.md).
PURPOSE_FIX = {
    "radio/television": "furniture/equipment",   # A42, n=181
    "domestic appliances": "radio/television",   # A43, n=280
    "repairs": "domestic appliances",            # A44, n=12
    "education": "repairs",                      # A45, n=22
    "retraining": "education",                   # A46, n=50
    "business": "retraining",                    # A48, n=9
    "others": "business",                        # A49, n=97
    "furniture/equipment": "others",             # A410, n=12
}
STATUS_FIX = {"... < 100 DM": "... < 0 DM"}


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["purpose"] = df["purpose"].map(lambda v: PURPOSE_FIX.get(v, v))
    df["status"] = df["status"].map(lambda v: STATUS_FIX.get(v, v))
    for c in CATEGORICAL + [PROTECTED_SOURCE]:
        df[c] = df[c].astype(str)
    return df


def add_protected(df: pd.DataFrame) -> pd.DataFrame:
    """Derive protected attributes.

    sex: 'female' if the Statlog code is A92 ('female : divorced/separated/married').
         Caveat (Groemping 2019): in the corrected South German Credit data this code mixes
         female non-singles with male singles, so 'sex' here is a noisy label.
    age_group: 'young' (<25) vs 'adult' (>=25), the usual split for this dataset.
    """
    out = df.copy()
    out["sex"] = np.where(out[PROTECTED_SOURCE].str.startswith("female"), "female", "male")
    out["age_group"] = np.where(out["age"] < 25, "young", "adult")
    out["sex_age"] = out["sex"] + "_" + out["age_group"]
    return out


def load() -> pd.DataFrame:
    return add_protected(load_raw())


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def Xy(df: pd.DataFrame):
    return df[FEATURES].copy(), df[TARGET].to_numpy()
