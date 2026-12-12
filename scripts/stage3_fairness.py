"""Stage 3 — fairness audit of the credit model. Writes results/stage3.json and figures/stage3_*.png

Thesis under test: removing the gender column does not remove gender."""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lod import fairness as F
from lod.config import CATEGORICAL, FEATURES, FIGURES, N_BOOT, NUMERIC, RESULTS, SEEDS
from lod.data import load, make_preprocessor

df = load()
y = df.credit_risk.to_numpy()
THR = 0.5
out = {"threshold": THR}


def pipe(num=NUMERIC, cat=CATEGORICAL, C=1.0):
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=3000, C=C))])


def oof(model, X, seed, weights=None):
    """Out-of-fold probabilities (5-fold stratified CV) so that every applicant is scored by a
    model that never saw them; sample weights are passed to the classifier when given."""
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = np.zeros(len(X))
    for tr, te in skf.split(X, y):
        kw = {} if weights is None else {"clf__sample_weight": weights[tr]}
        p[te] = model.fit(X.iloc[tr], y[tr], **kw).predict_proba(X.iloc[te])[:, 1]
    return p


# ------------------------------------------------ 1. baseline "unaware" model (no sex column)
P = {s: oof(pipe(), df[FEATURES], s) for s in SEEDS}
perf = [{"auc": roc_auc_score(y, P[s]), "accuracy": accuracy_score(y, P[s] >= THR)} for s in SEEDS]
out["baseline_performance"] = pd.DataFrame(perf).agg(["mean", "std"]).round(4).to_dict()

groups = {"sex": df.sex.to_numpy(), "age_group": df.age_group.to_numpy(), "sex_x_age": df.sex_age.to_numpy()}
audit = {}
for gname, g in groups.items():
    yhat = (P[0] >= THR).astype(int)
    rates = F.group_rates(y, yhat, g)
    entry = {"rates_seed0": rates.round(3).to_dict(orient="index")}
    for mname, fn in F.METRICS.items():
        est, lo, hi = F.bootstrap_ci(fn, y, yhat, g, n_boot=N_BOOT, seed=0)
        across = [fn(y, (P[s] >= THR).astype(int), g) for s in SEEDS]
        entry[mname] = {"estimate": est, "ci95": [lo, hi], "seed_mean": float(np.mean(across)),
                        "seed_std": float(np.std(across))}
    # base rates in the labels (the model can only be as 'fair' as the history it learns from)
    entry["label_good_rate"] = pd.Series(y).groupby(g).mean().round(3).to_dict()
    audit[gname] = entry
out["audit_unaware"] = audit
print(json.dumps({k: {m: audit[k][m] for m in F.METRICS} for k in audit}, indent=1))

# ------------------------------------------------ 2. fairness through unawareness?
X_aware = df[FEATURES + ["personal_status_sex"]]
P_aw = oof(pipe(cat=CATEGORICAL + ["personal_status_sex"]), X_aware, 0)
g = groups["sex"]
out["aware_vs_unaware_sex"] = {
    "aware": {m: F.bootstrap_ci(fn, y, (P_aw >= THR).astype(int), g, N_BOOT, 0) for m, fn in F.METRICS.items()},
    "unaware": {m: F.bootstrap_ci(fn, y, (P[0] >= THR).astype(int), g, N_BOOT, 0) for m, fn in F.METRICS.items()},
    "auc_aware": roc_auc_score(y, P_aw), "auc_unaware": roc_auc_score(y, P[0]),
}
# the unaware score still separates the sexes:
out["score_separates_sex_auc"] = float(roc_auc_score(g == "female", 1 - P[0]))

# ------------------------------------------------ 3. proxy hunt: can the features recover sex?
sexy = (g == "female").astype(int)
skf = StratifiedKFold(5, shuffle=True, random_state=0)
proxy_all = {
    "logreg": float(roc_auc_score(sexy, cross_val_predict(pipe(), df[FEATURES], sexy, cv=skf, method="predict_proba")[:, 1])),
    "gboost": float(roc_auc_score(sexy, cross_val_predict(
        Pipeline([("pre", make_preprocessor()), ("clf", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0))]),
        df[FEATURES], sexy, cv=skf, method="predict_proba")[:, 1])),
}
single = {}
for c in FEATURES:
    num = [c] if c in NUMERIC else []; cat = [c] if c in CATEGORICAL else []
    pp = cross_val_predict(pipe(num, cat), df[[c]], sexy, cv=skf, method="predict_proba")[:, 1]
    single[c] = float(roc_auc_score(sexy, pp))
single = dict(sorted(single.items(), key=lambda kv: -kv[1]))
out["proxy"] = {"sex_from_all_features_auc": proxy_all, "sex_from_single_feature_auc": single}
print("proxy", proxy_all, list(single.items())[:5])
top_proxy = list(single)[0]
out["top_proxy"] = top_proxy
ct = pd.crosstab(df[top_proxy] if top_proxy in CATEGORICAL else pd.qcut(df[top_proxy], 4), df.sex, normalize="index").round(3)
out["top_proxy_table"] = ct.to_string()

# drop the top-3 proxies: does the gap go away, and what does it cost?
top3 = list(single)[:3]
keep_num = [c for c in NUMERIC if c not in top3]; keep_cat = [c for c in CATEGORICAL if c not in top3]
P_np = oof(pipe(keep_num, keep_cat), df[keep_num + keep_cat], 0)
out["drop_top3_proxies"] = {"dropped": top3, "auc": roc_auc_score(y, P_np),
                            "dp_diff_sex": F.bootstrap_ci(F.demographic_parity_diff, y, (P_np >= THR).astype(int), g, N_BOOT, 0)}

# ------------------------------------------------ 4. mitigation + trade-off curves
curve_rw = []
for a in np.linspace(0, 3, 13):
    rec = []
    for s in SEEDS:
        # Kamiran-Calders weights for (sex, label) cells blended with uniform weights:
        # strength 0 = no mitigation, 1 = classic reweighing, >1 pushes further towards parity
        w = np.clip(F.reweighing_weights(y, g, strength=a), 0.05, None)
        p = oof(pipe(), df[FEATURES], s, weights=w)
        yh = (p >= THR).astype(int)
        rec.append({"accuracy": accuracy_score(y, yh), "auc": roc_auc_score(y, p),
                    "dp_diff": F.demographic_parity_diff(y, yh, g), "eo_diff": F.equalized_odds_diff(y, yh, g)})
    r = pd.DataFrame(rec)
    curve_rw.append({"strength": float(a), **{f"{k}_mean": float(r[k].mean()) for k in r},
                     **{f"{k}_std": float(r[k].std()) for k in r}})
curve_rw = pd.DataFrame(curve_rw)

curve_th = []
for tf in np.round(np.arange(0.30, 0.56, 0.025), 3):
    rec = []
    for s in SEEDS:
        yh = F.apply_group_thresholds(P[s], g, {"female": tf, "male": THR})
        rec.append({"accuracy": accuracy_score(y, yh), "dp_diff": F.demographic_parity_diff(y, yh, g),
                    "eo_diff": F.equalized_odds_diff(y, yh, g)})
    r = pd.DataFrame(rec)
    curve_th.append({"female_threshold": float(tf), **{f"{k}_mean": float(r[k].mean()) for k in r},
                     **{f"{k}_std": float(r[k].std()) for k in r}})
curve_th = pd.DataFrame(curve_th)
curve_rw.to_csv(RESULTS / "stage3_tradeoff_reweighing.csv", index=False)
curve_th.to_csv(RESULTS / "stage3_tradeoff_thresholds.csv", index=False)
print(curve_rw.round(3).to_string()); print(curve_th.round(3).to_string())

# Operating point we deploy. Rule fixed before looking at the curve: the smallest reweighing
# strength with mean DP difference (sex) < 0.03 and accuracy loss < 0.5 percentage points.
# Reweighing (not group thresholds) because it needs sex only at training time, never at decision time.
base_acc = curve_rw.accuracy_mean.iloc[0]
ok = curve_rw[(curve_rw.dp_diff_mean < 0.03) & (base_acc - curve_rw.accuracy_mean < 0.005)]
STRENGTH = float(ok.strength.min()) if len(ok) else 1.0
out["selected_reweighing_strength"] = STRENGTH
print("selected strength", STRENGTH)
w1 = np.clip(F.reweighing_weights(y, g, STRENGTH), 0.05, None)
P_rw = {s: oof(pipe(), df[FEATURES], s, weights=w1) for s in SEEDS}
dep = {}
for gname, gg in groups.items():
    dep[gname] = {m: {"estimate_ci_seed0": F.bootstrap_ci(fn, y, (P_rw[0] >= THR).astype(int), gg, N_BOOT, 0),
                      "seed_mean_std": [float(np.mean([fn(y, (P_rw[s] >= THR).astype(int), gg) for s in SEEDS])),
                                        float(np.std([fn(y, (P_rw[s] >= THR).astype(int), gg) for s in SEEDS]))]}
                  for m, fn in F.METRICS.items()}
dep["performance"] = pd.DataFrame([{"auc": roc_auc_score(y, P_rw[s]), "accuracy": accuracy_score(y, P_rw[s] >= THR)}
                                   for s in SEEDS]).agg(["mean", "std"]).round(4).to_dict()
out["reweighed_selected"] = dep

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].errorbar(curve_rw.dp_diff_mean, curve_rw.accuracy_mean, xerr=curve_rw.dp_diff_std, yerr=curve_rw.accuracy_std,
               marker="o", capsize=3, label="reweighing (strength 0→3)")
ax[0].errorbar(curve_th.dp_diff_mean, curve_th.accuracy_mean, xerr=curve_th.dp_diff_std, yerr=curve_th.accuracy_std,
               marker="s", capsize=3, label="female threshold 0.30→0.55")
ax[0].set_xlabel("demographic parity difference (sex) ↓"); ax[0].set_ylabel("accuracy ↑"); ax[0].legend()
ax[0].set_title("Accuracy vs fairness trade-off (mean ± sd, 5 seeds)")
ax[1].errorbar(curve_rw.eo_diff_mean, curve_rw.accuracy_mean, xerr=curve_rw.eo_diff_std, marker="o", capsize=3, label="reweighing")
ax[1].errorbar(curve_th.eo_diff_mean, curve_th.accuracy_mean, xerr=curve_th.eo_diff_std, marker="s", capsize=3, label="group threshold")
ax[1].set_xlabel("equalized odds difference (sex) ↓"); ax[1].set_ylabel("accuracy"); ax[1].legend()
ax[1].set_title("…and the price in equalized odds")
plt.tight_layout(); plt.savefig(FIGURES / "stage3_tradeoff.png", dpi=120); plt.close()

# group-rate figure with CIs
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
yhat0 = (P[0] >= THR).astype(int)
for a, (gname, gg) in zip(ax, groups.items()):
    labs = sorted(np.unique(gg)); rng = np.random.default_rng(0)
    for j, metric in enumerate(["selection_rate", "tpr", "fpr"]):
        est, lo, hi = [], [], []
        for lab in labs:
            m = gg == lab
            j_ = ["selection_rate", "tpr", "fpr"].index(metric)
            val = F._rates(y[m], yhat0[m], gg[m])[j_][0]
            bs = []
            for _ in range(500):
                i = rng.integers(0, m.sum(), m.sum())
                bs.append(F._rates(y[m][i], yhat0[m][i], gg[m][i])[j_][0])
            est.append(val); lo.append(val - np.nanquantile(bs, .025)); hi.append(np.nanquantile(bs, .975) - val)
        a.errorbar(np.arange(len(labs)) + j * 0.2 - 0.2, est, yerr=[lo, hi], fmt="o", capsize=3, label=metric)
    a.set_xticks(range(len(labs))); a.set_xticklabels(labs, rotation=15); a.set_title(f"unaware model by {gname}"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIGURES / "stage3_group_rates.png", dpi=120); plt.close()

# proxy figure
fig, ax = plt.subplots(figsize=(7, 4.5))
s_ = pd.Series(single).sort_values()
s_.plot.barh(ax=ax, color=["#c0504d" if v > 0.6 else "grey" for v in s_]); ax.axvline(0.5, color="k", ls="--")
ax.set_xlabel("ROC-AUC of predicting 'female' from this feature alone (5-fold CV)")
ax.set_title(f"Proxy hunt — all features together: AUC {proxy_all['gboost']:.2f} (GBM), {proxy_all['logreg']:.2f} (LR)")
plt.tight_layout(); plt.savefig(FIGURES / "stage3_proxies.png", dpi=120); plt.close()

json.dump(out, open(RESULTS / "stage3.json", "w"), indent=2, default=float)
print(json.dumps({k: out[k] for k in ["aware_vs_unaware_sex", "score_separates_sex_auc", "drop_top3_proxies"]}, indent=1, default=float))
print(json.dumps(dep, indent=1, default=float))
