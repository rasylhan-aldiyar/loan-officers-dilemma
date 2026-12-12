"""Stage 1 — customer segmentation. Writes results/stage1.json and figures/stage1_*.png"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from lod import clustering as C
from lod.config import FEATURES, FIGURES, N_BOOT_STABILITY, RESULTS, SEEDS
from lod.data import load, make_preprocessor
from lod.log import get_logger

log = get_logger("stage1")

df = load()
X = make_preprocessor().fit_transform(df[FEATURES])
Z, pca = C.embed_pca(X, 0.8)
log.info("PCA dims for 80%% variance: %d", Z.shape[1])
out = {"n": len(df), "encoded_dims": X.shape[1], "pca_dims_80": int(Z.shape[1])}

# ---------- EDA: data quality ----------
from lod.config import CATEGORICAL, NUMERIC
from lod.data import load_raw

raw = load_raw()
out["data_quality"] = {
    "missing_values_total": int(raw.isna().sum().sum()),
    "duplicate_rows": int(raw.duplicated().sum()),
    "duplicate_rows_ignoring_target": int(raw.drop(columns="credit_risk").duplicated().sum()),
    "numeric_summary": raw[NUMERIC].describe().round(2).to_dict(),
}
log.info("missing=%d duplicates=%d", out["data_quality"]["missing_values_total"], out["data_quality"]["duplicate_rows"])


def cramers_v(a, b):
    from scipy.stats import chi2_contingency
    ct = pd.crosstab(a, b)
    chi2 = chi2_contingency(ct, correction=False)[0]
    return float(np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1))))


spear = df[NUMERIC + ["credit_risk"]].corr(method="spearman")
assoc = {c: cramers_v(df[c], df.credit_risk) for c in CATEGORICAL + ["sex", "age_group"]}
out["correlation"] = {"spearman_with_target": spear["credit_risk"].drop("credit_risk").round(3).to_dict(),
                      "cramers_v_with_target": {k: round(v, 3) for k, v in sorted(assoc.items(), key=lambda kv: -kv[1])},
                      "max_abs_numeric_pair": float(spear.where(~np.eye(len(spear), dtype=bool)).abs().max().max())}
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
im = ax[0].imshow(spear, cmap="RdBu_r", vmin=-1, vmax=1)
ax[0].set_xticks(range(len(spear))); ax[0].set_xticklabels(spear.columns, rotation=60, ha="right")
ax[0].set_yticks(range(len(spear))); ax[0].set_yticklabels(spear.columns)
for i in range(len(spear)):
    for j in range(len(spear)):
        ax[0].text(j, i, f"{spear.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, ax=ax[0]); ax[0].set_title("Spearman correlation (numeric + target)")
pd.Series(assoc).sort_values().plot.barh(ax=ax[1], color="#4f81bd")
ax[1].set_title("Cramér's V with credit_risk (categorical)")
plt.tight_layout(); plt.savefig(FIGURES / "stage1_correlation.png", dpi=120); plt.close()

# ---------- EDA: distributions ----------
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for a, c in zip(ax.flat[:3], ["duration", "amount", "age"]):
    for y, lab in [(1, "good"), (0, "bad")]:
        a.hist(df.loc[df.credit_risk == y, c], bins=30, alpha=.6, label=lab)
    a.set_title(c); a.legend()
for a, c in zip(ax.flat[3:], ["status", "sex", "age_group"]):
    (1 - df.groupby(c).credit_risk.mean()).sort_values().plot.barh(ax=a, color="#c0504d")
    a.set_title(f"bad-credit rate by {c}"); a.set_xlabel("P(bad)")
plt.tight_layout(); plt.savefig(FIGURES / "stage1_eda.png", dpi=120); plt.close()
out["eda"] = {
    "bad_rate": float(1 - df.credit_risk.mean()),
    "bad_rate_by_sex": (1 - df.groupby("sex").credit_risk.mean()).round(3).to_dict(),
    "bad_rate_by_age_group": (1 - df.groupby("age_group").credit_risk.mean()).round(3).to_dict(),
    "n_by_sex": df.sex.value_counts().to_dict(),
}

# ---------- k selection: 3 methods x 3-4 criteria x 5 seeds ----------
ks = C.k_selection(Z, seeds=SEEDS)
summ = ks.groupby(["method", "k"]).agg(["mean", "std"]).drop(columns="seed")
summ_mean = ks.groupby(["method", "k"]).mean(numeric_only=True).reset_index()
votes = C.vote_k(summ_mean)
print(votes)
out["k_votes"] = votes
out["k_table"] = {f"{m}_k{k}": {c: [round(summ.loc[(m, k), (c, 'mean')], 4),
                                     round(float(np.nan_to_num(summ.loc[(m, k), (c, 'std')])), 4)]
                                 for c in ["silhouette", "calinski_harabasz", "davies_bouldin"]}
                  for m, k in summ.index}

fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
for m, g in summ_mean.groupby("method"):
    for a, c in zip(ax, ["silhouette", "calinski_harabasz", "davies_bouldin", "bic"]):
        if c in g and g[c].notna().any():
            a.plot(g.k, g[c], marker="o", label=m)
for a, c in zip(ax, ["silhouette ↑", "Calinski-Harabasz ↑", "Davies-Bouldin ↓", "GMM BIC ↓"]):
    a.set_title(c); a.set_xlabel("k"); a.legend()
plt.tight_layout(); plt.savefig(FIGURES / "stage1_k_selection.png", dpi=120); plt.close()

# ---------- stability: 20 bootstrap samples, ARI ----------
stab = {}
for m in ["kmeans", "ward"]:
    for k in range(2, 9):
        a = C.bootstrap_stability(Z, m, k, N_BOOT_STABILITY, seed=0)
        stab[f"{m}_k{k}"] = [float(a.mean()), float(a.std())]
out["stability_ari"] = stab
print("stability", stab)

# choose final k: the criteria disagree (see votes), so we combine 4 criteria for k-means by a
# Borda rank-sum: silhouette (high), Calinski-Harabasz (high), Davies-Bouldin (low) and
# bootstrap stability ARI (high). A partition that changes when the sample changes is not a
# business segment, so stability is a criterion, not an afterthought.
all_votes = [v for d in votes.values() for v in d.values()]
cand = pd.Series(all_votes).value_counts()
km = summ_mean[summ_mean.method == "kmeans"].set_index("k")
km["ari"] = [stab[f"kmeans_k{k}"][0] for k in km.index]
ranks = pd.DataFrame({"silhouette": km.silhouette.rank(ascending=False),
                      "calinski_harabasz": km.calinski_harabasz.rank(ascending=False),
                      "davies_bouldin": km.davies_bouldin.rank(),
                      "stability_ari": km.ari.rank(ascending=False)})
ranks["rank_sum"] = ranks.sum(axis=1)
print(ranks)
K = int(ranks.rank_sum.idxmin())
K_VOTE = int(cand.index[0])
out["chosen_k"] = K
out["majority_vote_k"] = K_VOTE
out["kmeans_rank_table"] = {int(k): r.to_dict() for k, r in ranks.iterrows()}
out["vote_counts"] = {int(k): int(v) for k, v in cand.items()}

# ---------- final segmentation (k-means, seed 0) + agreement with other methods ----------
lab_km = C.fit_labels("kmeans", Z, K, 0)
lab_w = C.fit_labels("ward", Z, K, 0)
lab_g = C.fit_labels("gmm", Z, K, 0)
from sklearn.metrics import adjusted_rand_score as ARI
out["agreement_ari"] = {"kmeans_vs_ward": ARI(lab_km, lab_w), "kmeans_vs_gmm": ARI(lab_km, lab_g),
                        "ward_vs_gmm": ARI(lab_w, lab_g)}
df["segment"] = lab_km

prof = []
for s, g in df.groupby("segment"):
    prof.append({
        "segment": int(s), "size": len(g),
        "bad_rate": round(1 - g.credit_risk.mean(), 3),
        "female_share": round((g.sex == "female").mean(), 3),
        "young_share": round((g.age_group == "young").mean(), 3),
        "median_age": float(g.age.median()), "median_amount": float(g.amount.median()),
        "median_duration": float(g.duration.median()),
        **{f"top_{c}": f"{g[c].mode()[0]} ({(g[c] == g[c].mode()[0]).mean():.0%})"
           for c in ["status", "credit_history", "purpose", "savings", "employment_duration",
                     "property", "housing", "job", "telephone"]},
    })
prof = pd.DataFrame(prof)
prof.to_csv(RESULTS / "stage1_profiles.csv", index=False)
print(prof.T)
out["profiles"] = prof.to_dict(orient="records")

# ---------- 2 dimensionality reductions: PCA and t-SNE (two perplexities) ----------
Z2 = Z[:, :2]
emb = {p: TSNE(2, perplexity=p, random_state=0, init="pca").fit_transform(Z) for p in (5, 30)}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for a, (E, t) in zip(ax, [(Z2, f"PCA (PC1 {pca.explained_variance_ratio_[0]:.0%}, PC2 {pca.explained_variance_ratio_[1]:.0%})"),
                          (emb[5], "t-SNE perplexity 5"), (emb[30], "t-SNE perplexity 30")]):
    sc = a.scatter(E[:, 0], E[:, 1], c=lab_km, cmap="tab10", s=8, vmin=0, vmax=9)
    a.set_title(t); a.set_xticks([]); a.set_yticks([])
plt.suptitle(f"k-means segments (k={K}) in two projections"); plt.tight_layout()
plt.savefig(FIGURES / "stage1_projections.png", dpi=120); plt.close()

# ---------- the trap: null models ----------
def null_experiment(k):
    real_sil = [C.criteria(Z, C.fit_labels("kmeans", Z, k, s))["silhouette"] for s in SEEDS]
    perm, gauss, perm_ari = [], [], []
    for s in range(20):
        Xn = make_preprocessor().fit_transform(C.permute_columns(df[FEATURES], s))
        Zn = C.embed_pca(Xn, 0.8)[0][:, :Z.shape[1]]          # same dimensionality as real
        perm.append(C.criteria(Zn, C.fit_labels("kmeans", Zn, k, s))["silhouette"])
        if s < 5:
            perm_ari.append(C.bootstrap_stability(Zn, "kmeans", k, 20, seed=s).mean())
        Zg = C.gaussian_null(Z, s)
        gauss.append(C.criteria(Zg, C.fit_labels("kmeans", Zg, k, s))["silhouette"])
    return real_sil, perm, gauss, perm_ari


out["null_model"] = {}
for k in sorted({K, K_VOTE}):
    real_sil, null_perm, null_gauss, null_ari = null_experiment(k)
    out["null_model"][f"k{k}"] = {
        "real_silhouette": [float(np.mean(real_sil)), float(np.std(real_sil))],
        "perm_null_silhouette": [float(np.mean(null_perm)), float(np.std(null_perm))],
        "gauss_null_silhouette": [float(np.mean(null_gauss)), float(np.std(null_gauss))],
        "real_stability_ari": stab[f"kmeans_k{k}"],
        "perm_null_stability_ari": [float(np.mean(null_ari)), float(np.std(null_ari))],
        "empirical_p_perm": float((np.sum(np.array(null_perm) >= np.mean(real_sil)) + 1) / 21),
        "empirical_p_gauss": float((np.sum(np.array(null_gauss) >= np.mean(real_sil)) + 1) / 21),
    }
    if k == K:
        keep = (real_sil, null_perm, null_gauss)
print(out["null_model"])
real_sil, null_perm, null_gauss = keep
Zg = C.gaussian_null(Z, 0)
lg = C.fit_labels("kmeans", Zg, K, 0)
Eg = TSNE(2, perplexity=5, random_state=0, init="pca").fit_transform(Zg)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].hist(null_perm, bins=10, alpha=.7, label="column-permuted null")
ax[0].hist(null_gauss, bins=10, alpha=.7, label="single-Gaussian null")
ax[0].axvline(np.mean(real_sil), color="k", lw=2, label="real data")
ax[0].set_xlabel(f"silhouette, k-means k={K}"); ax[0].legend(); ax[0].set_title("Real vs null silhouette (20 nulls)")
ax[1].scatter(Eg[:, 0], Eg[:, 1], c=lg, cmap="tab10", s=8, vmin=0, vmax=9)
ax[1].set_title("t-SNE (perp. 5) of ONE Gaussian blob: 'clusters' anyway"); ax[1].set_xticks([]); ax[1].set_yticks([])
plt.tight_layout(); plt.savefig(FIGURES / "stage1_null_model.png", dpi=120); plt.close()

df[["segment"]].to_csv(RESULTS / "stage1_segments.csv", index=False)
json.dump(out, open(RESULTS / "stage1.json", "w"), indent=2, default=float)
print("done")
