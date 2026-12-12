"""Stage 2 — synthetic minority (bad-credit) cases: CVAE and conditional WGAN-GP vs SMOTE.
Writes results/stage2.json and figures/stage2_*.png"""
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
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from lod import generative as G
from lod.config import FEATURES, FIGURES, RESULTS, SEEDS
from lod.data import load, make_preprocessor

df = load()
QUICK = "--quick" in sys.argv          # used by CI smoke test
EPOCHS, ITERS = (30, 100) if QUICK else (300, 3000)
SEEDS_RUN = SEEDS[:1] if QUICK else SEEDS
BETAS = [0.1, 0.5, 1.0, 2.0, 4.0, 8.0]


def classifiers(seed):
    return {"logreg": LogisticRegression(max_iter=3000, C=1.0),
            "hgb": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)}


def evaluate(clf, Xtr, ytr, Xte, yte):
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    yhat = (p >= 0.5).astype(int)
    return {"auc": roc_auc_score(yte, p), "bal_acc": balanced_accuracy_score(yte, yhat),
            "recall_bad": recall_score(yte, yhat, pos_label=0), "f1_bad": f1_score(yte, yhat, pos_label=0)}


rows, quality, tstr = [], [], []
models_seed0 = {}
for s in SEEDS_RUN:
    tr, te = train_test_split(df, test_size=0.25, stratify=df.credit_risk, random_state=s)
    pre = make_preprocessor().fit(tr[FEATURES])
    Xtr, Xte = pre.transform(tr[FEATURES]), pre.transform(te[FEATURES])
    L = G.Layout.from_preprocessor(pre, Xtr)
    ytr, yte = tr.credit_risk.to_numpy(), te.credit_risk.to_numpy()
    n_bad, n_good = (ytr == 0).sum(), (ytr == 1).sum()
    need = n_good - n_bad

    vae = G.CVAE(L, latent=8, beta=1.0).fit(Xtr, ytr, epochs=EPOCHS, seed=s)
    gan = G.CWGANGP(L).fit(Xtr, ytr, iters=ITERS, seed=s)
    if s == SEEDS_RUN[0]:
        models_seed0 = dict(vae=vae, gan=gan, pre=pre, Xtr=Xtr, ytr=ytr, tr=tr, L=L)

    # --- oversampling sets (bad class topped up to balance) ---
    ros = RandomOverSampler(random_state=s).fit_resample(Xtr, ytr)
    # SMOTE in the encoded space, then the same decoding as the generators (argmax per one-hot
    # group, integer rounding). Note: imblearn's SMOTENC produced near-uniform categories with
    # pandas 3 string columns in our environment, so we do not use it.
    sm_all, sm_y = SMOTE(random_state=s).fit_resample(Xtr, ytr)
    sm_new = L.harden(sm_all[len(Xtr):])
    sets = {
        "none": (Xtr, ytr),
        "random_oversampling": ros,
        "smote": (np.vstack([Xtr, sm_new]), sm_y),
        "cvae": (np.vstack([Xtr, vae.sample(need, 0, seed=s)]), np.r_[ytr, np.zeros(need)]),
        "cwgan_gp": (np.vstack([Xtr, gan.sample(need, 0, seed=s)]), np.r_[ytr, np.zeros(need)]),
    }
    for name, (Xa, ya) in sets.items():
        for cname, clf in classifiers(s).items():
            rows.append({"seed": s, "augment": name, "clf": cname, **evaluate(clf, Xa, ya, Xte, yte)})

    # --- quality, mode collapse and privacy of the synthetic BAD cases ---
    real_bad = Xtr[ytr == 0]
    synth = {"cvae": vae.sample(len(real_bad), 0, seed=100 + s),
             "cwgan_gp": gan.sample(len(real_bad), 0, seed=100 + s),
             "smote": sm_new[: len(real_bad)]}
    for name, S in synth.items():
        quality.append({"seed": s, "generator": name, "c2st_auc": G.c2st_auc(real_bad, S, s),
                        **G.mode_collapse_report(real_bad, S, L, n_cells=10, seed=s),
                        **G.dcr_report(Xtr, Xte, S)})
    # reference: real held-out bad cases vs real train bad cases
    quality.append({"seed": s, "generator": "real_holdout (reference)",
                    "c2st_auc": G.c2st_auc(real_bad, Xte[yte == 0], s),
                    **G.mode_collapse_report(real_bad, Xte[yte == 0], L, n_cells=10, seed=s),
                    **G.dcr_report(Xtr, Xte, Xte[yte == 0])})

    # --- train on synthetic, test on real (TSTR) ---
    for name, gen in [("cvae", vae), ("cwgan_gp", gan)]:
        Xs = np.vstack([gen.sample(n_good, 1, seed=200 + s), gen.sample(n_bad, 0, seed=300 + s)])
        ys = np.r_[np.ones(n_good), np.zeros(n_bad)]
        tstr.append({"seed": s, "train_on": name, **evaluate(LogisticRegression(max_iter=3000), Xs, ys, Xte, yte)})
    tstr.append({"seed": s, "train_on": "real (TRTR)", **evaluate(LogisticRegression(max_iter=3000), Xtr, ytr, Xte, yte)})
    print("seed", s, "done", flush=True)

R = pd.DataFrame(rows); Q = pd.DataFrame(quality); T = pd.DataFrame(tstr)
R.to_csv(RESULTS / "stage2_oversampling_runs.csv", index=False)
Q.to_csv(RESULTS / "stage2_quality_runs.csv", index=False)
T.to_csv(RESULTS / "stage2_tstr_runs.csv", index=False)
agg = lambda d, by: d.drop(columns="seed").groupby(by).agg(["mean", "std"]).round(4)
out = {"oversampling": agg(R, ["clf", "augment"]).to_string(),
       "quality": agg(Q, "generator").to_string(), "tstr": agg(T, "train_on").to_string()}
print(out["oversampling"]); print(out["quality"]); print(out["tstr"])

# paired difference vs. no augmentation (logreg, AUC and recall_bad), mean +- std over seeds
paired = {}
for cname in ["logreg", "hgb"]:
    base = R[(R.augment == "none") & (R.clf == cname)].set_index("seed")
    for a in ["random_oversampling", "smote", "cvae", "cwgan_gp"]:
        x = R[(R.augment == a) & (R.clf == cname)].set_index("seed")
        for m in ["auc", "recall_bad", "bal_acc"]:
            dlt = x[m] - base[m]
            paired[f"{cname}|{a}|{m}"] = [float(dlt.mean()), float(dlt.std())]
out["paired_vs_none"] = paired

# ---------------- beta sweep (CVAE) ----------------
m0 = models_seed0
beta_rows = []
for b in BETAS:
    for s in SEEDS_RUN:
        tr, te = train_test_split(df, test_size=0.25, stratify=df.credit_risk, random_state=s)
        pre = make_preprocessor().fit(tr[FEATURES])
        Xtr, ytr = pre.transform(tr[FEATURES]), tr.credit_risk.to_numpy()
        L = G.Layout.from_preprocessor(pre, Xtr)
        Xte, yte = pre.transform(te[FEATURES]), te.credit_risk.to_numpy()
        v = G.CVAE(L, 8, beta=b).fit(Xtr, ytr, epochs=EPOCHS, seed=s)
        ev = v.evaluate(Xte, yte)
        S = v.sample((ytr == 0).sum(), 0, seed=s)
        beta_rows.append({"beta": b, "seed": s, **ev, "c2st_auc": G.c2st_auc(Xtr[ytr == 0], S, s),
                          "distinct_ratio": G.mode_collapse_report(Xtr[ytr == 0], S, L, 10, s)["distinct_ratio"]})
    print("beta", b, flush=True)
B = pd.DataFrame(beta_rows); B.to_csv(RESULTS / "stage2_beta_sweep_runs.csv", index=False)
Bm = B.drop(columns="seed").groupby("beta").agg(["mean", "std"])
out["beta_sweep"] = Bm.round(4).to_string(); print(out["beta_sweep"])
fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
for a, c, t in zip(ax, ["recon", "kl", "active_units", "c2st_auc"],
                   ["reconstruction loss (test) ↓", "KL (test)", "active latent units (of 8)", "C2ST AUC (0.5 = ideal)"]):
    a.errorbar(Bm.index, Bm[(c, "mean")], yerr=Bm[(c, "std")], marker="o", capsize=3)
    a.set_xscale("log"); a.set_xlabel("beta"); a.set_title(t)
plt.tight_layout(); plt.savefig(FIGURES / "stage2_beta_sweep.png", dpi=120); plt.close()

# ---------------- latent space plot + probe + interpolation ----------------
vae, gan, pre, Xtr, ytr, tr, L = (m0[k] for k in ["vae", "gan", "pre", "Xtr", "ytr", "tr", "L"])
Zl = vae.embed(Xtr, ytr)
P2 = PCA(2).fit_transform(Zl)
from sklearn.model_selection import cross_val_score
probe = {t: float(cross_val_score(LogisticRegression(max_iter=2000), Zl, (tr[t] == v).astype(int),
                                  cv=5, scoring="roc_auc").mean())
         for t, v in [("sex", "female"), ("age_group", "young")]}
probe["credit_risk"] = float(cross_val_score(LogisticRegression(max_iter=2000), Zl, ytr, cv=5, scoring="roc_auc").mean())
out["latent_probe_auc"] = probe
print("latent probe", probe)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a, (c, t) in zip(ax, [(ytr, "credit risk (1 = good)"), ((tr.sex == "female").to_numpy(), "sex = female"),
                          (tr.age.to_numpy(), "age")]):
    sc = a.scatter(P2[:, 0], P2[:, 1], c=c, s=8, cmap="viridis"); plt.colorbar(sc, ax=a); a.set_title(f"CVAE latent (PCA of μ) — {t}")
plt.tight_layout(); plt.savefig(FIGURES / "stage2_latent.png", dpi=120); plt.close()


def decode_df(M):
    num = pre.named_transformers_["num"]; ohe = pre.named_transformers_["cat"]
    d = pd.DataFrame(num.inverse_transform(M[:, :L.n_num]), columns=pre.transformers_[0][2])
    cats = ohe.inverse_transform(M[:, L.n_num:])
    for i, c in enumerate(pre.transformers_[1][2]):
        d[c] = cats[:, i]
    return d


# interpolate between a young short-loan applicant and an older long big-loan applicant (both bad)
bad = tr[ytr == 0].reset_index(drop=True); Zb = Zl[ytr == 0]
i0 = int(((bad.age < 25) & (bad.amount < 2000)).to_numpy().nonzero()[0][0])
i1 = int(((bad.age > 45) & (bad.amount > 7000)).to_numpy().nonzero()[0][0])
ts = np.linspace(0, 1, 9)
path = np.array([(1 - t) * Zb[i0] + t * Zb[i1] for t in ts])
dec = decode_df(vae.decode_np(path, 0)); dec.insert(0, "t", ts)
scorer = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
dec["P(good) by logreg"] = scorer.predict_proba(vae.decode_np(path, 0))[:, 1].round(3)
cols = ["t", "duration", "amount", "age", "status", "purpose", "employment_duration", "housing", "P(good) by logreg"]
dec[cols].round(1).to_csv(RESULTS / "stage2_interpolation.csv", index=False)
out["interpolation"] = dec[cols].round(1).to_string(); print(out["interpolation"])
# GAN interpolation in noise space
zg = np.random.default_rng(0).standard_normal((2, gan.noise))
gpath = np.array([(1 - t) * zg[0] + t * zg[1] for t in ts])
gdec = decode_df(gan.sample(len(gpath), 0, z=gpath))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for a, D, t in [(ax[0], dec, "CVAE latent path (bad class)"), (ax[1], gdec.assign(t=ts), "cWGAN-GP noise path (bad class)")]:
    a.plot(ts, D.duration, "o-", label="duration (months)"); a.plot(ts, D.age, "s-", label="age (years)")
    a2 = a.twinx(); a2.plot(ts, D.amount, "^-", color="C2", label="amount (DM)"); a2.set_ylabel("amount")
    a.set_xlabel("interpolation t"); a.set_title(t); a.legend(loc="upper left")
plt.tight_layout(); plt.savefig(FIGURES / "stage2_interpolation.png", dpi=120); plt.close()

# training curves
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
h = np.array(vae.history); ax[0].plot(h[:, 1], label="recon"); ax[0].plot(h[:, 2], label="KL"); ax[0].legend(); ax[0].set_title("CVAE training (seed 0)")
h = np.array(gan.history); ax[1].plot(h[:, 0], h[:, 1], label="critic Wasserstein estimate"); ax[1].legend(); ax[1].set_title("cWGAN-GP training (seed 0)")
plt.tight_layout(); plt.savefig(FIGURES / "stage2_training.png", dpi=120); plt.close()

# oversampling comparison figure
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
order = ["none", "random_oversampling", "smote", "cvae", "cwgan_gp"]
for a, m in zip(ax, ["auc", "recall_bad"]):
    g = R[R.clf == "logreg"].groupby("augment")[m].agg(["mean", "std"]).loc[order]
    a.bar(range(len(order)), g["mean"], yerr=g["std"], capsize=4, color=["grey", "C0", "C1", "C2", "C3"])
    a.set_xticks(range(len(order))); a.set_xticklabels(order, rotation=20); a.set_title(f"logreg {m} (mean ± sd, 5 splits)")
    a.set_ylim(g["mean"].min() - 0.1, min(1, g["mean"].max() + 0.08))
plt.tight_layout(); plt.savefig(FIGURES / "stage2_oversampling.png", dpi=120); plt.close()

json.dump(out, open(RESULTS / "stage2.json", "w"), indent=2)
print("done")
