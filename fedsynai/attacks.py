"""Privacy attacks used to *measure* leakage (and to show why the defences are needed).

1. shadow_mia          - shadow-model membership inference (Shokri et al.): attack classifier on loss/confidence features.
2. dcr_mia             - membership inference against SYNTHETIC data via distance-to-closest-record.
3. gradient_inversion  - reconstruct a client's private record from a shared gradient (analytic + optimisation-based).
"""
from __future__ import annotations
import copy
import numpy as np, torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from .model import MLP
from .fl import local_train


# ------------------------------------------------------------------------------------------- shadow-model MIA
@torch.no_grad()
def _feats(model, X, y):
    model.eval()
    z = model(torch.as_tensor(X)); p = torch.sigmoid(z).numpy()
    yy = np.asarray(y)
    loss = -(yy * np.log(p + 1e-9) + (1 - yy) * np.log(1 - p + 1e-9))
    pc = np.where(yy == 1, p, 1 - p)
    ent = -(p * np.log(p + 1e-9) + (1 - p) * np.log(1 - p + 1e-9))
    return np.column_stack([loss, pc, ent, yy])


def shadow_mia(prep, target, X_mem, y_mem, X_non, y_non, shadow_epochs=20, n_shadow=6, n_eval=2000, seed=0):
    """AUC of an attack classifier trained purely on shadow models (attacker knows only auxiliary data
    drawn from the same distribution and the training recipe). 0.5 = no leakage."""
    rng = np.random.default_rng(seed)
    Xa, ya = prep.X_aux, prep.y_aux
    F, L = [], []
    for s in range(n_shadow):
        perm = rng.permutation(len(Xa)); half = len(Xa) // 2
        mi, ni = perm[:half], perm[half:2 * half]
        torch.manual_seed(seed * 100 + s)
        sh = MLP(prep.n_features)
        local_train(sh, Xa[mi], ya[mi], epochs=shadow_epochs, lr=1e-3, bs=128, seed=seed * 100 + s)
        F += [_feats(sh, Xa[mi], ya[mi]), _feats(sh, Xa[ni], ya[ni])]
        L += [np.ones(len(mi)), np.zeros(len(ni))]
    atk = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(np.vstack(F), np.concatenate(L))
    a = rng.choice(len(X_mem), min(n_eval, len(X_mem), len(X_non)), replace=False)
    b = rng.choice(len(X_non), len(a), replace=False)
    f = np.vstack([_feats(target, X_mem[a], y_mem[a]), _feats(target, X_non[b], y_non[b])])
    lab = np.concatenate([np.ones(len(a)), np.zeros(len(a))])
    sc = atk.predict_proba(f)[:, 1]
    # attack "advantage" = max over thresholds of TPR - FPR
    order = np.argsort(-sc); tp = np.cumsum(lab[order]) / lab.sum(); fp = np.cumsum(1 - lab[order]) / (1 - lab).sum()
    return {"auc": float(roc_auc_score(lab, sc)), "advantage": float(np.max(tp - fp))}


# ------------------------------------------------------------------------------------------- synthetic-data MIA
def dcr_mia(X_syn, X_mem, X_non, n=2000, seed=0):
    """Membership inference on synthetic data: members sit closer to some synthetic row than non-members?"""
    rng = np.random.default_rng(seed)
    m = rng.choice(len(X_mem), min(n, len(X_mem), len(X_non)), replace=False)
    o = rng.choice(len(X_non), len(m), replace=False)
    S = torch.as_tensor(X_syn[: 6000])
    dm = torch.cdist(torch.as_tensor(X_mem[m]), S).min(1).values.numpy()
    dn = torch.cdist(torch.as_tensor(X_non[o]), S).min(1).values.numpy()
    lab = np.concatenate([np.ones(len(m)), np.zeros(len(o))])
    return {"auc": float(roc_auc_score(lab, -np.concatenate([dm, dn]))),
            "median_dcr_members": float(np.median(dm)), "median_dcr_nonmembers": float(np.median(dn))}


# ------------------------------------------------------------------------------------------- gradient inversion
def _grad_vec(model, x, y):
    model.eval()
    model.zero_grad()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
    gs = torch.autograd.grad(loss, list(model.parameters()))
    return torch.cat([g.reshape(-1) for g in gs])


def analytic_inversion(model, g_flat, d_in):
    """Single-record batch: for the first Linear layer dL/dW[j,:] = delta_j * x and dL/db[j] = delta_j, hence
    x = dL/dW[j,:] / dL/db[j]  -- the private record is read off the gradient *exactly*."""
    W = g_flat[: model.net[0].out_features * d_in].view(model.net[0].out_features, d_in)
    b = g_flat[model.net[0].out_features * d_in: model.net[0].out_features * d_in + model.net[0].out_features]
    j = int(b.abs().argmax())
    return (W[j] / b[j]).detach()


def optimisation_inversion(model, g_target, d_in, batch, steps=400, lr=0.05, seed=0, y_known=None):
    """Deep-Leakage-from-Gradients: optimise dummy inputs so their gradient matches the observed one."""
    torch.manual_seed(seed)
    x = torch.randn(batch, d_in, requires_grad=True)
    y = (y_known if y_known is not None else torch.zeros(batch))
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        model.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        gs = torch.autograd.grad(loss, list(model.parameters()), create_graph=True)
        gv = torch.cat([g.reshape(-1) for g in gs])
        (1 - torch.nn.functional.cosine_similarity(gv, g_target, dim=0) + 1e-3 * ((gv - g_target) ** 2).mean()).backward()
        opt.step()
    return x.detach()


def recon_quality(x_true, x_rec, groups):
    """cosine similarity + fraction of categorical attributes recovered exactly."""
    cos = float(torch.nn.functional.cosine_similarity(x_true, x_rec, dim=0))
    ok = [int(x_true[s:e].argmax() == x_rec[s:e].argmax()) for s, e in groups]
    return {"cosine": cos, "cat_recovered": float(np.mean(ok)) if ok else float("nan"),
            "mae": float((x_true - x_rec).abs().mean())}


def run_gradient_inversion(prep, model, n_victims=20, batch_sizes=(1, 4, 16), sigma_dp=1.0, clip=1.0, n_clients=4,
                           seed=0, steps=300):
    """For each defence, attempt to reconstruct a victim record. Returns summary + one decoded example."""
    rng = np.random.default_rng(seed)
    d = prep.n_features; groups = prep.cat_groups
    out = {"defences": {}, "examples": []}
    names = ["none", "secure_agg", "dp_noise"]
    for dname in names:
        out["defences"][dname] = {}
    for B in batch_sizes:
        res = {n: [] for n in names}
        for v in range(n_victims):
            idx = rng.choice(len(prep.X_train), B * n_clients, replace=False)
            X = torch.as_tensor(prep.X_train[idx]); y = torch.as_tensor(prep.y_train[idx])
            vx, vy = X[:B], y[:B]                                   # the victim client's batch
            g_vic = _grad_vec(model, vx, vy)
            # (a) no defence: server sees the victim's own gradient
            if B == 1:
                xr = analytic_inversion(model, g_vic, d)
            else:
                xr = optimisation_inversion(model, g_vic, d, B, steps=steps, seed=v, y_known=vy)
            q = [recon_quality(vx[i], xr[i] if xr.dim() > 1 else xr, groups) for i in range(1)]
            res["none"].append(q[0])
            # (b) secure aggregation: server only sees the SUM over all clients' gradients
            g_sum = sum(_grad_vec(model, X[k * B:(k + 1) * B], y[k * B:(k + 1) * B]) for k in range(n_clients))
            xs = optimisation_inversion(model, g_sum, d, B * n_clients if B > 1 else n_clients, steps=steps, seed=v,
                                        y_known=y if B > 1 else y[:n_clients])
            best = max((recon_quality(vx[0], xs[i], groups) for i in range(len(xs))), key=lambda r: r["cosine"])  # attacker's best guess (generous)
            res["secure_agg"].append(best)
            # (c) DP-SGD style noise on the victim's gradient (per-sample clip + Gaussian noise)
            gn = g_vic * min(1.0, clip / (g_vic.norm() + 1e-12)) + torch.randn_like(g_vic) * sigma_dp * clip / B
            if B == 1:
                xd = analytic_inversion(model, gn, d)
            else:
                xd = optimisation_inversion(model, gn, d, B, steps=steps, seed=v, y_known=vy)
            res["dp_noise"].append(recon_quality(vx[0], xd[0] if xd.dim() > 1 else xd, groups))
            if v == 0 and B == 1:
                out["examples"].append({"true": vx[0].tolist(), "none": xr.tolist(), "secure_agg": xs[0].tolist(), "dp_noise": xd.tolist()})
        for n in names:
            out["defences"][n][str(B)] = {k: float(np.nanmean([r[k] for r in res[n]])) for k in ("cosine", "cat_recovered", "mae")}
            out["defences"][n][str(B)]["cosine_std"] = float(np.std([r["cosine"] for r in res[n]]))
    return out
