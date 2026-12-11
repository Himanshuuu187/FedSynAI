"""Differential privacy toolkit.

* DP-SGD (record-level DP) - per-sample gradient clipping + Gaussian noise, implemented with torch.func so it
  works for any model; privacy is accounted with Opacus' RDP accountant (Poisson-subsampled Gaussian).
* Client-level DP update mechanism (DP-FedAvg style): clip each client update, add Gaussian noise; optionally
  *distributed* noise (each client adds sigma*C/sqrt(n)) so it composes with secure aggregation and no trusted server.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch.func import functional_call, vmap, grad
from opacus.accountants.analysis import rdp as _rdp
from opacus.accountants.utils import get_noise_multiplier

ALPHAS = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))


def epsilon_dpsgd(sigma: float, q: float, steps: int, delta: float = 1e-5) -> float:
    if sigma <= 0 or steps <= 0:
        return float("inf") if sigma <= 0 else 0.0
    r = _rdp.compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=ALPHAS)
    return float(_rdp.get_privacy_spent(orders=ALPHAS, rdp=r, delta=delta)[0])


def calibrate_sigma(target_eps: float, q: float, steps: int, delta: float = 1e-5) -> float:
    return float(get_noise_multiplier(target_epsilon=target_eps, target_delta=delta, sample_rate=q, steps=steps,
                                      accountant="rdp", epsilon_tolerance=0.01))


def per_sample_grads(model, loss_one, params, *batch):
    """Return a flat [B, P] matrix of per-sample gradients of loss_one(params, *sample)."""
    g = vmap(grad(loss_one), in_dims=(None,) + (0,) * len(batch))(params, *batch)
    return torch.cat([g[k].reshape(g[k].shape[0], -1) for k in params], dim=1)


def dp_aggregate_grads(G: torch.Tensor, clip: float, sigma: float, expected_batch: float, gen) -> torch.Tensor:
    """Clip per-sample gradient rows to norm `clip`, sum, add N(0, (sigma*clip)^2), divide by expected batch size."""
    norms = G.norm(dim=1, keepdim=True)
    G = G * torch.clamp(clip / (norms + 1e-12), max=1.0)
    total = G.sum(0)
    if sigma > 0:
        total = total + torch.randn(total.shape, generator=gen) * sigma * clip
    return total / expected_batch


def clip_and_noise_updates(deltas: list, clip: float, sigma: float, gen, distributed: bool = False):
    """Client-level DP. deltas: list of flat tensors. Returns (list of clipped(+noised) tensors, clipped fraction).
    distributed=True: each client adds N(0, (sigma*clip)^2 / n) so the SUM carries total noise std sigma*clip
    (needed so noise survives secure aggregation without a trusted server)."""
    n = len(deltas); out, nclip = [], 0
    for d in deltas:
        nrm = d.norm().item(); nclip += nrm > clip
        d = d * min(1.0, clip / (nrm + 1e-12))
        if distributed and sigma > 0:
            d = d + torch.randn(d.shape, generator=gen) * sigma * clip / math.sqrt(n)
        out.append(d)
    return out, nclip / n


def epsilon_client_level(sigma: float, rounds: int, delta: float = 1e-5) -> float:
    """Client-level (user-level) epsilon of the Gaussian mechanism over `rounds` full-participation rounds (RDP)."""
    if sigma <= 0:
        return float("inf")
    best = float("inf")
    for a in ALPHAS:
        best = min(best, rounds * a / (2 * sigma ** 2) + math.log(1 / delta) / (a - 1))
    return best
