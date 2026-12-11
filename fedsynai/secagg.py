"""Secure aggregation (pairwise-mask protocol in the style of Bonawitz et al., 2017).

Each client i generates an X25519 key pair. For every other client j the pair derives a shared secret
(Diffie-Hellman) -> a seed -> a pseudo-random mask vector in Z_{2^64}. Client i ADDS the mask for j>i and
SUBTRACTS it for j<i, so all masks cancel exactly in the sum. The server only ever sees masked, uniformly
random-looking vectors, and learns nothing but the SUM of the clients' updates.

Model updates are encoded as fixed-point integers (scale 2^24) so that cancellation is exact (mod 2^64).
Scope: semi-honest server, no client dropout inside a round (the full protocol uses Shamir secret sharing
to recover from dropouts; documented as a limitation).
"""
from __future__ import annotations
import hashlib
import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives import serialization

SCALE = float(2 ** 24)
_PUB = dict(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)


class SecAggClient:
    def __init__(self, cid: int):
        self.cid = cid
        self._sk = X25519PrivateKey.generate()
        self.public_key = self._sk.public_key().public_bytes(**_PUB)

    def _pair_seed(self, other_pub: bytes, round_id: int) -> int:
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey
        shared = self._sk.exchange(X25519PublicKey.from_public_bytes(other_pub))
        return int.from_bytes(hashlib.sha256(shared + round_id.to_bytes(8, "big")).digest()[:8], "big")

    def mask(self, update: np.ndarray, peers: dict, round_id: int) -> np.ndarray:
        """update: float vector. peers: {cid: public_key}. Returns the masked uint64 vector sent to the server."""
        x = np.round(update.astype(np.float64) * SCALE).astype(np.int64).astype(np.uint64)
        for j, pub in peers.items():
            if j == self.cid:
                continue
            rng = np.random.default_rng(self._pair_seed(pub, round_id))
            m = rng.integers(0, np.iinfo(np.uint64).max, size=x.shape, dtype=np.uint64, endpoint=True)
            x = x + m if self.cid < j else x - m          # uint64 arithmetic wraps mod 2^64
        return x


def aggregate_masked(masked: list) -> np.ndarray:
    """Server side: sum of masked vectors (mod 2^64) -> decoded float SUM of the true updates."""
    total = np.zeros_like(masked[0])
    for m in masked:
        total = total + m
    return total.astype(np.int64).astype(np.float64) / SCALE


class SecureAggregator:
    """Runs the full protocol for one round over a list of client updates (simulation of the message flow)."""
    def __init__(self, n_clients: int):
        self.clients = [SecAggClient(i) for i in range(n_clients)]
        self.pubs = {c.cid: c.public_key for c in self.clients}
        self.round = 0
        self.last_masked = None

    def sum(self, updates: list) -> np.ndarray:
        self.round += 1
        self.last_masked = [c.mask(u, self.pubs, self.round) for c, u in zip(self.clients, updates)]
        return aggregate_masked(self.last_masked)
