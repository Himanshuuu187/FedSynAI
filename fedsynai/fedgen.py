"""FedSynAI federated synthetic-data generator: a conditional tabular VAE trained with federated averaging
(optionally with record-level DP-SGD at every client). The generator is conditioned on the class label, so a
client that almost never sees the minority class still receives realistic minority-class synthetic rows
learned collaboratively from the other clients - without any raw record leaving its owner.

Output lives directly in the classifier's feature space (scaled numerics + one-hot categoricals).
"""
from __future__ import annotations
import copy, math
import numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call
from . import privacy as P


class CVAE(nn.Module):
    def __init__(self, n_num, groups, hidden=128, latent=16, beta=0.5):
        super().__init__()
        self.n_num, self.groups, self.latent, self.beta = n_num, groups, latent, beta
        d = n_num + sum(e - s for s, e in groups)
        self.d = d
        self.enc = nn.Sequential(nn.Linear(d + 1, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu, self.lv = nn.Linear(hidden, latent), nn.Linear(hidden, latent)
        self.dec = nn.Sequential(nn.Linear(latent + 1, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, d))

    def encode(self, x, y):
        h = self.enc(torch.cat([x, y.unsqueeze(-1)], -1)); return self.mu(h), self.lv(h).clamp(-8, 4)

    def decode(self, z, y):
        return self.dec(torch.cat([z, y.unsqueeze(-1)], -1))

    def loss(self, x, y, eps):
        mu, lv = self.encode(x, y)
        z = mu + eps * torch.exp(0.5 * lv)
        out = self.decode(z, y)
        rec = 0.5 * ((out[..., :self.n_num] - x[..., :self.n_num]) ** 2).sum(-1)
        for s, e in self.groups:
            rec = rec + F.cross_entropy(out[..., s:e], x[..., s:e].argmax(-1), reduction="none")
        kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(-1)
        return rec + self.beta * kl

    @torch.no_grad()
    def sample(self, y: torch.Tensor, resid_std: torch.Tensor, gen=None):
        z = torch.randn(len(y), self.latent, generator=gen)
        out = self.decode(z, y)
        num = out[:, :self.n_num] + torch.randn(len(y), self.n_num, generator=gen) * resid_std
        cats = []
        for s, e in self.groups:
            idx = torch.multinomial(F.softmax(out[:, s:e], -1), 1, generator=gen).squeeze(1)
            cats.append(F.one_hot(idx, e - s).float())
        return torch.cat([num] + cats, 1)


def local_train_gen(model, X, y, epochs=2, lr=2e-3, bs=128, seed=0, dp=None):
    g = torch.Generator().manual_seed(seed)
    X, y = torch.as_tensor(X), torch.as_tensor(y)
    n = len(X); opt = torch.optim.Adam(model.parameters(), lr=lr)
    if dp is None:
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, bs):
                b = perm[i:i + bs]; opt.zero_grad()
                model.loss(X[b], y[b], torch.randn(len(b), model.latent, generator=g)).mean().backward(); opt.step()
        return model
    q = min(1.0, bs / n); steps = epochs * math.ceil(n / bs)

    def loss_one(params, x, t, e):
        return functional_call(model, params, (x.unsqueeze(0), t.unsqueeze(0), e.unsqueeze(0)), kwargs=None).sum() \
            if False else functional_call(model, params, (x.unsqueeze(0), t.unsqueeze(0), e.unsqueeze(0)), strict=False)
    # functional_call routes through forward(); use a thin wrapper module instead
    class W(nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, x, t, e): return s.m.loss(x, t, e).sum()
    wrap = W(model)

    def loss_one(params, x, t, e):                         # noqa: F811
        return functional_call(wrap, params, (x.unsqueeze(0), t.unsqueeze(0), e.unsqueeze(0)))

    for _ in range(steps):
        sel = torch.rand(n, generator=g) < q
        if sel.sum() == 0: continue
        params = {k: v.detach() for k, v in wrap.named_parameters()}
        eps = torch.randn(int(sel.sum()), model.latent, generator=g)
        G = P.per_sample_grads(wrap, loss_one, params, X[sel], y[sel], eps)
        flat = P.dp_aggregate_grads(G, dp["clip"], dp["sigma"], q * n, g)
        i = 0; opt.zero_grad()
        for p in model.parameters():
            p.grad = flat[i:i + p.numel()].view_as(p).clone(); i += p.numel()
        opt.step()
    return model


def get_flat(m): return torch.cat([p.data.view(-1) for p in m.parameters()]).clone()
def set_flat(m, v):
    i = 0
    for p in m.parameters(): n = p.numel(); p.data.copy_(v[i:i + n].view_as(p)); i += n


class FedGenerator:
    """Holds the trained global generator and the class prior; samples class-balanced synthetic data."""
    def __init__(self, model, resid_std, prep):
        self.model, self.resid_std, self.prep = model, resid_std, prep

    def sample(self, n, pos_frac, seed=0):
        g = torch.Generator().manual_seed(seed)
        npos = int(round(n * pos_frac))
        y = torch.cat([torch.ones(npos), torch.zeros(n - npos)])
        X = self.model.sample(y, self.resid_std, g).numpy().astype(np.float32)
        perm = np.random.default_rng(seed).permutation(n)
        return X[perm], y.numpy()[perm]

    def to_dataframe(self, X, y):
        """Decode feature-space rows back to a human-readable table (for display / fidelity checks)."""
        ct, spec, nn_ = self.prep.transformer, self.prep.spec, self.prep.n_numeric
        cols = {}
        plain = [c for c in spec.numeric if c not in spec.log_cols]
        k = 0
        sc = ct.named_transformers_["num"]
        for i, c in enumerate(plain):
            cols[c] = X[:, k] * sc.scale_[i] + sc.mean_[i]; k += 1
        if spec.log_cols:
            ss = ct.named_transformers_["logn"][-1]
            for i, c in enumerate(spec.log_cols):
                cols[c] = np.expm1(X[:, k] * ss.scale_[i] + ss.mean_[i]); k += 1
        if spec.categorical:
            cats = ct.named_transformers_["cat"].categories_
            for c, (s, e), cc in zip(spec.categorical, self.prep.cat_groups, cats):
                cols[c] = np.array(cc)[X[:, s:e].argmax(1)]
        df = pd.DataFrame(cols)[spec.numeric + spec.categorical]
        for c in spec.numeric: df[c] = df[c].round(2)
        df[spec.target] = np.where(y == 1, spec.positive, "other")
        return df


def train_federated_generator(prep, parts, rounds=30, local_epochs=2, lr=2e-3, bs=128, dp=None, seed=0, hidden=128, latent=16):
    """FedAvg over client VAEs. dp = {"eps":8, "delta":1e-5, "clip":1.0} -> record-level DP-SGD per client."""
    torch.manual_seed(seed)
    model = CVAE(prep.n_numeric, prep.cat_groups, hidden, latent)
    sigmas, eps_list = [None] * len(parts), None
    if dp:
        sigmas, eps_list = [], []
        for idx in parts:
            q = min(1.0, bs / len(idx)); steps = rounds * local_epochs * math.ceil(len(idx) / bs)
            s = P.calibrate_sigma(dp["eps"], q, steps, dp.get("delta", 1e-5)); sigmas.append(s)
            eps_list.append(P.epsilon_dpsgd(s, q, steps, dp.get("delta", 1e-5)))
    for r in range(rounds):
        gv = get_flat(model); ds, sz = [], []
        for k, idx in enumerate(parts):
            loc = copy.deepcopy(model)
            local_train_gen(loc, prep.X_train[idx], prep.y_train[idx], local_epochs, lr, bs, seed * 9973 + r * 31 + k,
                            dp={"clip": dp["clip"], "sigma": sigmas[k]} if dp else None)
            ds.append(get_flat(loc) - gv); sz.append(len(idx))
        w = torch.tensor(sz, dtype=torch.float32); w /= w.sum()
        set_flat(model, gv + sum(wi * d for wi, d in zip(w, ds)))
    # residual std of numeric reconstruction (public statistic released with the generator)
    model.eval()
    with torch.no_grad():
        Xa, ya = torch.as_tensor(prep.X_aux), torch.as_tensor(prep.y_aux)      # server-side public aux split
        mu, lv = model.encode(Xa, ya); out = model.decode(mu, ya)
        resid = (out[:, :model.n_num] - Xa[:, :model.n_num]).std(0)
    return FedGenerator(model, resid, prep), (float(max(eps_list)) if eps_list else None)
