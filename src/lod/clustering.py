"""Stage 1: clustering, dimensionality reduction, model selection, stability and null models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture


def embed_pca(X: np.ndarray, var: float = 0.8, seed: int = 0):
    pca = PCA(n_components=var, svd_solver="full", random_state=seed).fit(X)
    return pca.transform(X), pca


def fit_labels(method: str, Z: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    if method == "kmeans":
        return KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
    if method == "ward":
        return AgglomerativeClustering(k, linkage="ward").fit_predict(Z)
    if method == "gmm":
        return GaussianMixture(k, covariance_type="diag", n_init=3, random_state=seed).fit(Z).predict(Z)
    raise ValueError(method)


def criteria(Z: np.ndarray, labels: np.ndarray) -> dict:
    return {
        "silhouette": float(silhouette_score(Z, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(Z, labels)),
        "davies_bouldin": float(davies_bouldin_score(Z, labels)),
    }


def k_selection(Z, ks=range(2, 9), methods=("kmeans", "ward", "gmm"), seeds=(0, 1, 2, 3, 4)):
    rows = []
    for m in methods:
        for k in ks:
            for s in (seeds if m != "ward" else seeds[:1]):  # ward is deterministic
                lab = fit_labels(m, Z, k, s)
                r = {"method": m, "k": k, "seed": s, **criteria(Z, lab)}
                if m == "gmm":
                    r["bic"] = float(GaussianMixture(k, covariance_type="diag", n_init=3,
                                                     random_state=s).fit(Z).bic(Z))
                rows.append(r)
    return pd.DataFrame(rows)


def vote_k(summary: pd.DataFrame) -> dict:
    """Each criterion votes for its best k (per method, on seed-averaged scores)."""
    votes = {}
    for m, g in summary.groupby("method"):
        g = g.set_index("k")
        v = {"silhouette": int(g["silhouette"].idxmax()),
             "calinski_harabasz": int(g["calinski_harabasz"].idxmax()),
             "davies_bouldin": int(g["davies_bouldin"].idxmin())}
        if "bic" in g and g["bic"].notna().any():
            v["bic"] = int(g["bic"].idxmin())
        votes[m] = v
    return votes


def _assign_nearest(Z_ref, lab_ref, Z_new):
    cents = np.stack([Z_ref[lab_ref == c].mean(0) for c in np.unique(lab_ref)])
    d = ((Z_new[:, None, :] - cents[None]) ** 2).sum(-1)
    return d.argmin(1)


def bootstrap_stability(Z, method, k, n_boot=20, seed=0) -> np.ndarray:
    """ARI between the full-data clustering and clusterings fitted on bootstrap samples,
    both evaluated on all points (bootstrap model extended by nearest centroid)."""
    rng = np.random.default_rng(seed)
    ref = fit_labels(method, Z, k, seed)
    aris = []
    for b in range(n_boot):
        idx = rng.integers(0, len(Z), len(Z))
        lab_b = fit_labels(method, Z[idx], k, seed + b + 1)
        pred = _assign_nearest(Z[idx], lab_b, Z)
        aris.append(adjusted_rand_score(ref, pred))
    return np.array(aris)


def permute_columns(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Null model: shuffle every column independently. Marginals are kept,
    all dependence between features (i.e. any real segment structure) is destroyed."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    for c in out.columns:
        out[c] = rng.permutation(out[c].to_numpy())
    return out


def gaussian_null(Z: np.ndarray, seed: int) -> np.ndarray:
    """Null model 2: one multivariate Gaussian with the same mean/covariance (exactly 1 cluster)."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(Z.mean(0), np.cov(Z, rowvar=False), size=len(Z))
