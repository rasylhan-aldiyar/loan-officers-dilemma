"""Stage 2: conditional VAE and conditional WGAN-GP for mixed-type tabular data,
plus evaluation helpers (quality, mode collapse, privacy)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

torch.set_num_threads(2)


class Layout:
    """Describes the encoded matrix: first n_num scaled numeric columns, then one-hot groups."""

    def __init__(self, n_num: int, group_sizes: list[int]):
        self.n_num = n_num
        self.groups = []
        start = n_num
        for g in group_sizes:
            self.groups.append((start, start + g))
            start += g
        self.dim = start

    @classmethod
    def from_preprocessor(cls, pre, X_encoded=None):
        """If X_encoded (training matrix) is given, generated numerics are rounded to integers
        and clipped to the training range (all numeric German Credit fields are integers)."""
        num = pre.named_transformers_["num"]
        ohe = pre.named_transformers_["cat"]
        lay = cls(len(num.mean_), [len(c) for c in ohe.categories_])
        lay.mean, lay.scale = num.mean_, num.scale_
        if X_encoded is not None:
            raw = X_encoded[:, : lay.n_num] * lay.scale + lay.mean
            lay.lo, lay.hi = raw.min(0), raw.max(0)
        return lay

    def _round_numeric(self, x):
        if getattr(self, "lo", None) is None:
            return x
        raw = np.clip(np.round(x[:, : self.n_num] * self.scale + self.mean), self.lo, self.hi)
        x[:, : self.n_num] = (raw - self.mean) / self.scale
        return x

    def harden(self, x: np.ndarray) -> np.ndarray:
        """Turn soft categorical outputs into exact one-hot vectors (argmax per group)."""
        x = np.asarray(x, dtype=np.float64).copy()
        for a, b in self.groups:
            idx = x[:, a:b].argmax(1)
            x[:, a:b] = 0.0
            x[np.arange(len(x)), a + idx] = 1.0
        return self._round_numeric(x)

    def activate(self, h: torch.Tensor, tau: float | None = None) -> torch.Tensor:
        """Generator output activation: identity for numerics, (gumbel-)softmax per group."""
        parts = [h[:, : self.n_num]]
        for a, b in self.groups:
            parts.append(F.gumbel_softmax(h[:, a:b], tau=tau) if tau else F.softmax(h[:, a:b], 1))
        return torch.cat(parts, 1)

    def recon_loss(self, logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        loss = F.mse_loss(logits[:, : self.n_num], x[:, : self.n_num], reduction="sum")
        for a, b in self.groups:
            loss = loss + F.cross_entropy(logits[:, a:b], x[:, a:b].argmax(1), reduction="sum")
        return loss / len(x)


def _mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, o))


class CVAE(nn.Module):
    def __init__(self, layout: Layout, latent: int = 8, beta: float = 1.0):
        super().__init__()
        self.L, self.latent, self.beta = layout, latent, beta
        self.enc = _mlp(layout.dim + 1, 2 * latent)
        self.dec = _mlp(latent + 1, layout.dim)

    def encode(self, x, y):
        h = self.enc(torch.cat([x, y], 1))
        return h[:, : self.latent], h[:, self.latent:].clamp(-8, 8)

    def decode(self, z, y):
        return self.dec(torch.cat([z, y], 1))

    def loss(self, x, y):
        mu, lv = self.encode(x, y)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        rec = self.L.recon_loss(self.decode(z, y), x)
        kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(1).mean()
        return rec + self.beta * kl, rec, kl

    def fit(self, X, y, epochs=300, bs=64, lr=1e-3, seed=0):
        torch.manual_seed(seed)
        X = torch.tensor(X, dtype=torch.float32)
        Y = torch.tensor(y, dtype=torch.float32)[:, None]
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        g = torch.Generator().manual_seed(seed)
        self.history = []
        for _ in range(epochs):
            perm = torch.randperm(len(X), generator=g)
            tot = []
            for i in range(0, len(X), bs):
                idx = perm[i:i + bs]
                loss_, r, k = self.loss(X[idx], Y[idx])
                opt.zero_grad(); loss_.backward(); opt.step()
                tot.append([loss_.item(), r.item(), k.item()])
            self.history.append(np.mean(tot, 0))
        return self

    @torch.no_grad()
    def evaluate(self, X, y):
        X = torch.tensor(X, dtype=torch.float32); Y = torch.tensor(y, dtype=torch.float32)[:, None]
        mu, lv = self.encode(X, Y)
        rec = self.L.recon_loss(self.decode(mu, Y), X).item()
        kl_dim = (-0.5 * (1 + lv - mu.pow(2) - lv.exp())).mean(0)
        active = int((mu.var(0) > 0.01).sum())
        return {"recon": rec, "kl": float(kl_dim.sum()), "active_units": active}

    @torch.no_grad()
    def embed(self, X, y):
        mu, _ = self.encode(torch.tensor(X, dtype=torch.float32),
                            torch.tensor(y, dtype=torch.float32)[:, None])
        return mu.numpy()

    @torch.no_grad()
    def decode_np(self, Z, y):
        Z = torch.tensor(Z, dtype=torch.float32)
        Y = torch.full((len(Z), 1), float(y)) if np.isscalar(y) else torch.tensor(y, dtype=torch.float32)[:, None]
        return self.L.harden(self.L.activate(self.decode(Z, Y)).numpy())

    def sample(self, n, y, seed=0):
        rng = np.random.default_rng(seed)
        return self.decode_np(rng.standard_normal((n, self.latent)), y)


class CWGANGP(nn.Module):
    """Conditional Wasserstein GAN with gradient penalty (Gulrajani et al., 2017)."""

    def __init__(self, layout: Layout, noise: int = 32, tau: float = 0.5):
        super().__init__()
        self.L, self.noise, self.tau = layout, noise, tau
        self.G = _mlp(noise + 1, layout.dim, 256)
        self.D = _mlp(layout.dim + 1, 1, 256)

    def gen(self, z, y, hard=False):
        out = self.L.activate(self.G(torch.cat([z, y], 1)), tau=self.tau)
        return out

    def fit(self, X, y, iters=3000, bs=64, n_critic=5, lam=10.0, lr=1e-4, seed=0):
        torch.manual_seed(seed)
        X = torch.tensor(X, dtype=torch.float32)
        Y = torch.tensor(y, dtype=torch.float32)[:, None]
        oG = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.9))
        oD = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.9))
        self.history = []
        for it in range(iters):
            for _ in range(n_critic):
                idx = torch.randint(0, len(X), (bs,))
                xr, yr = X[idx], Y[idx]
                xf = self.gen(torch.randn(bs, self.noise), yr).detach()
                eps = torch.rand(bs, 1)
                xh = (eps * xr + (1 - eps) * xf).requires_grad_(True)
                dh = self.D(torch.cat([xh, yr], 1))
                grad = torch.autograd.grad(dh.sum(), xh, create_graph=True)[0]
                gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()
                lossD = self.D(torch.cat([xf, yr], 1)).mean() - self.D(torch.cat([xr, yr], 1)).mean() + lam * gp
                oD.zero_grad(); lossD.backward(); oD.step()
            idx = torch.randint(0, len(X), (bs,))
            lossG = -self.D(torch.cat([self.gen(torch.randn(bs, self.noise), Y[idx]), Y[idx]], 1)).mean()
            oG.zero_grad(); lossG.backward(); oG.step()
            if it % 50 == 0:
                self.history.append([it, -lossD.item(), lossG.item()])
        return self

    @torch.no_grad()
    def sample(self, n, y, seed=0, z=None):
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(n, self.noise, generator=g) if z is None else torch.tensor(z, dtype=torch.float32)
        Y = torch.full((len(z), 1), float(y))
        h = self.G(torch.cat([z, Y], 1))
        return self.L.harden(self.L.activate(h).numpy())


# ---------------------------------------------------------------- evaluation
def c2st_auc(real: np.ndarray, synth: np.ndarray, seed=0) -> float:
    """Classifier two-sample test: AUC of a classifier separating real from synthetic.
    0.5 = indistinguishable, 1.0 = trivially separable."""
    n = min(len(real), len(synth))
    rng = np.random.default_rng(seed)
    A = real[rng.choice(len(real), n, replace=False)]
    B = synth[rng.choice(len(synth), n, replace=False)]
    X = np.vstack([A, B]); y = np.r_[np.zeros(n), np.ones(n)]
    p = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def mode_collapse_report(real: np.ndarray, synth: np.ndarray, layout: Layout, n_cells=20, seed=0) -> dict:
    """Concrete mode-collapse test.
    1) Category coverage: share of real categories (freq >= 1%) that the generator ever produces.
    2) NDB-style cell test: k-means (20 cells) fitted on real data; compare the share of real vs
       synthetic points per cell (Jensen-Shannon divergence) and count empty cells.
    3) Distinct-row ratio among synthetic samples."""
    cov = []
    for a, b in layout.groups:
        rf = real[:, a:b].mean(0); sf = synth[:, a:b].mean(0)
        present = rf >= 0.01
        cov.append(((sf > 0) & present).sum() / present.sum())
    km = KMeans(n_cells, n_init=5, random_state=seed).fit(real)
    pr = np.bincount(km.labels_, minlength=n_cells) / len(real)
    ps = np.bincount(km.predict(synth), minlength=n_cells) / len(synth)
    m = 0.5 * (pr + ps)
    kl = lambda p, q: np.sum(np.where(p > 0, p * np.log(p / q), 0))
    js = 0.5 * kl(pr, m) + 0.5 * kl(ps, m)
    distinct = len(np.unique(np.round(synth, 3), axis=0)) / len(synth)
    return {"category_coverage": float(np.mean(cov)), "cells_empty": int((ps == 0).sum()),
            "cell_js": float(js), "distinct_ratio": float(distinct)}


def dcr_report(train: np.ndarray, test: np.ndarray, synth: np.ndarray) -> dict:
    """Distance to closest record. If synthetic rows are much closer to training rows than
    unseen real rows are, the generator is (partly) copying individuals."""
    nn_ = NearestNeighbors(n_neighbors=1).fit(train)
    d_syn = nn_.kneighbors(synth)[0][:, 0]
    d_test = nn_.kneighbors(test)[0][:, 0]
    q05 = np.quantile(d_test, 0.05)
    return {"dcr_synth_median": float(np.median(d_syn)), "dcr_holdout_median": float(np.median(d_test)),
            "share_synth_closer_than_holdout_p5": float((d_syn < q05).mean()),
            "exact_copies": int((d_syn < 1e-6).sum())}
