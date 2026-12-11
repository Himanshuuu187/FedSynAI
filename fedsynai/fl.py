"""Federated training engine.

Supports: FedAvg / FedProx, robust aggregation (coordinate median, trimmed mean), secure aggregation,
DP-SGD (record-level) and client-level DP, synthetic-data augmentation, malicious clients, and accounting of
communication cost and privacy budget.
"""
from __future__ import annotations
import copy, math, time
import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from .model import MLP, get_flat, set_flat, n_params
from .metrics import evaluate
from . import privacy as P
from .secagg import SecureAggregator

import os
torch.set_num_threads(int(os.environ.get("FEDSYNAI_THREADS", 2)))
BCE = nn.BCEWithLogitsLoss()


# ----------------------------------------------------------------------------------------- local training
def local_train(model, X, y, epochs=2, lr=1e-3, bs=128, opt="adam", mu=0.0, gvec=None, seed=0,
                dp=None, return_info=False):
    """Train `model` in place on (X, y). dp = {"clip":C, "sigma":s} switches to DP-SGD (Poisson sampling)."""
    g = torch.Generator().manual_seed(seed)
    X, y = torch.as_tensor(X), torch.as_tensor(y)
    n = len(X)
    params0 = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    optim = (torch.optim.Adam(model.parameters(), lr=lr) if opt == "adam"
             else torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9))
    if dp is None:
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, bs):
                b = perm[i:i + bs]
                optim.zero_grad()
                loss = BCE(model(X[b]), y[b])
                if mu > 0:
                    loss = loss + 0.5 * mu * sum(((p - p0) ** 2).sum() for p, p0 in zip(model.parameters(), params0))
                loss.backward(); optim.step()
        return model
    # ---- DP-SGD ----
    model.eval()                                  # no dropout: per-sample gradients must be deterministic
    q = min(1.0, bs / n); steps = epochs * math.ceil(n / bs)
    names = [k for k, _ in model.named_parameters()]

    def loss_one(params, x, t):
        out = functional_call(model, params, (x.unsqueeze(0),))
        return BCE(out, t.unsqueeze(0))

    for _ in range(steps):
        sel = torch.rand(n, generator=g) < q
        if sel.sum() == 0:
            continue
        params = {k: v.detach() for k, v in model.named_parameters()}
        G = P.per_sample_grads(model, loss_one, params, X[sel], y[sel])
        flat = P.dp_aggregate_grads(G, dp["clip"], dp["sigma"], q * n, g)
        i = 0
        optim.zero_grad()
        for p in model.parameters():
            p.grad = flat[i:i + p.numel()].view_as(p).clone(); i += p.numel()
        if mu > 0:
            for p, p0 in zip(model.parameters(), params0):
                p.grad += mu * (p.data - p0)
        optim.step()
    return model


# ----------------------------------------------------------------------------------------- aggregation
def robust_aggregate(deltas: list, rule: str, sizes=None, trim: float = 0.2, weighting: str = "size") -> torch.Tensor:
    D = torch.stack(deltas)
    if rule == "fedavg":
        w = torch.tensor(sizes if weighting == "size" else [1.0] * len(deltas), dtype=torch.float32); w = w / w.sum()
        return (w[:, None] * D).sum(0)
    if rule == "median":
        return D.median(dim=0).values
    if rule == "trimmed":
        k = int(trim * len(deltas))
        S = D.sort(dim=0).values
        return S[k:len(deltas) - k].mean(0) if len(deltas) - 2 * k > 0 else S.mean(0)
    raise ValueError(rule)


# ----------------------------------------------------------------------------------------- the federated loop
def train_federated(prep, parts, rounds=20, local_epochs=2, lr=1e-3, bs=128, opt="adam",
                    algo="fedavg", mu=0.0, aggregator="fedavg",
                    secure=False, dp=None, extra=None, malicious=None, seed=0, observe=None, eval_every=1,
                    hidden=(128, 64), weighting="size", server_syn=None, server_ft_lr=3e-4, server_ft_epochs=1):
    """
    dp: None
        {"mode":"dpsgd", "eps":3.0, "delta":1e-5, "clip":1.0}            record-level DP-SGD, sigma calibrated per client
        {"mode":"cldp", "clip":1.0, "sigma":0.5, "distributed":bool}     client-level DP on updates
    extra: list (per client) of (X_syn, y_syn) or None.
    malicious: {"clients":[ids], "attack":"labelflip"|"signflip", "boost":5.0}
    observe: optional callback(round, deltas) giving the *server's view* of individual updates (for attack demos).
    server_syn: (X_syn, y_syn) class-balanced synthetic set held by the server; after every aggregation the global
                model is briefly fine-tuned on it (data-free calibration that counters client drift under label skew).
    Returns (model, history, info).
    """
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    glob = MLP(prep.n_features, hidden)
    npar = n_params(glob)
    K = len(parts)
    sa = SecureAggregator(K) if secure else None
    mal = set((malicious or {}).get("clients", []))
    # ---- privacy calibration (DP-SGD): one noise multiplier per client so each client reaches the target epsilon
    sigmas, eps_final = None, None
    if dp and dp["mode"] == "dpsgd":
        sigmas, eps_final = [], []
        for idx in parts:
            n_k = len(idx) + (len(extra[parts.index(idx)][0]) if extra and extra[parts.index(idx)] is not None else 0)
            q = min(1.0, bs / n_k); steps = rounds * local_epochs * math.ceil(n_k / bs)
            s = P.calibrate_sigma(dp["eps"], q, steps, dp.get("delta", 1e-5)); sigmas.append(s)
            eps_final.append(P.epsilon_dpsgd(s, q, steps, dp.get("delta", 1e-5)))
    hist, comm = [], 0
    for r in range(rounds):
        gvec = get_flat(glob)
        deltas, sizes = [], []
        for k, idx in enumerate(parts):
            Xk, yk = prep.X_train[idx], prep.y_train[idx]
            if extra is not None and extra[k] is not None:
                Xk = np.vstack([Xk, extra[k][0]]); yk = np.concatenate([yk, extra[k][1]])
            if k in mal and malicious["attack"] == "labelflip":
                yk = 1 - yk
            local = copy.deepcopy(glob)
            kdp = {"clip": dp["clip"], "sigma": sigmas[k]} if (dp and dp["mode"] == "dpsgd") else None
            local_train(local, Xk, yk, epochs=local_epochs, lr=lr, bs=bs, opt=opt,
                        mu=mu if algo == "fedprox" else 0.0, seed=seed * 100003 + r * 101 + k, dp=kdp)
            d = get_flat(local) - gvec
            if k in mal and malicious["attack"] == "signflip":
                d = -malicious.get("boost", 5.0) * d
            elif k in mal and malicious["attack"] == "labelflip":
                d = malicious.get("boost", 1.0) * d
            deltas.append(d); sizes.append(len(Xk))
        clip_frac = None
        if dp and dp["mode"] == "cldp":
            deltas, clip_frac = P.clip_and_noise_updates(deltas, dp["clip"], dp["sigma"], gen, dp.get("distributed", False))
        if observe is not None:
            observe(r, [d.clone() for d in deltas])
        if secure:                                    # server learns only the SUM (weights must be public => equal weights)
            tot = sa.sum([d.numpy() for d in deltas])
            upd = torch.from_numpy(tot / K).float()
            if dp and dp["mode"] == "cldp" and not dp.get("distributed", False) and dp["sigma"] > 0:
                upd = upd + torch.randn(upd.shape, generator=gen) * dp["sigma"] * dp["clip"] / K   # central noise after sum
            comm += K * npar * (8 + 4)                # uint64 up, float32 down
        else:
            upd = robust_aggregate(deltas, aggregator, sizes, weighting=weighting)
            if dp and dp["mode"] == "cldp" and not dp.get("distributed", False) and dp["sigma"] > 0:
                upd = upd + torch.randn(upd.shape, generator=gen) * dp["sigma"] * dp["clip"] / K
            comm += 2 * K * npar * 4
        set_flat(glob, gvec + upd)
        if server_syn is not None:
            local_train(glob, server_syn[0], server_syn[1], epochs=server_ft_epochs, lr=server_ft_lr, bs=bs, seed=seed * 7 + r)
        if (r + 1) % eval_every == 0 or r == rounds - 1:
            row = {"round": r + 1, **evaluate(glob, prep.X_test, prep.y_test), "comm_mb": comm / 1e6}
            if clip_frac is not None: row["clip_frac"] = clip_frac
            if dp and dp["mode"] == "cldp":
                row["epsilon"] = P.epsilon_client_level(dp["sigma"], r + 1, dp.get("delta", 1e-5))
            hist.append(row)
    info = {"comm_bytes": comm, "n_params": npar, "seconds": time.time() - t0, "sigmas": sigmas}
    if eps_final is not None:
        info["epsilon"] = float(max(eps_final)); info["epsilon_per_client"] = [float(e) for e in eps_final]
    elif dp and dp["mode"] == "cldp":
        info["epsilon"] = hist[-1]["epsilon"]
    return glob, hist, info


def train_centralized(prep, epochs=20, lr=1e-3, bs=128, seed=0, hidden=(128, 64), X=None, y=None, opt="adam"):
    """E1: all data pooled (non-private upper bound). Returns (model, history)."""
    torch.manual_seed(seed)
    m = MLP(prep.n_features, hidden)
    X = prep.X_train if X is None else X; y = prep.y_train if y is None else y
    hist = []
    for e in range(epochs):
        local_train(m, X, y, epochs=1, lr=lr, bs=bs, opt=opt, seed=seed * 7919 + e)
        hist.append({"round": e + 1, **evaluate(m, prep.X_test, prep.y_test)})
    return m, hist
