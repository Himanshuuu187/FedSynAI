"""Real client/server federated learning over gRPC with Flower: one server process + K client processes.
Each client process loads ONLY its own shard of the data; the server only ever receives model weights.

    python scripts/run_flower.py --clients 4 --rounds 8
"""
from __future__ import annotations
import json, multiprocessing as mp, os, sys, time
import numpy as np, torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)


def _shards(dataset, seed, K, alpha):
    from fedsynai.data import prepare, partition
    prep = prepare(dataset, seed)
    return prep, partition(prep.y_train, K, alpha, seed)


def run_client(cid, K, port, dataset, seed, alpha, epochs):
    import flwr as fl
    from fedsynai.model import MLP, get_flat, set_flat
    from fedsynai.fl import local_train
    prep, parts = _shards(dataset, seed, K, alpha)
    idx = parts[cid]
    X, y = prep.X_train[idx], prep.y_train[idx]            # this process never touches other shards
    model = MLP(prep.n_features)

    def to_vec(ps):
        return torch.cat([torch.as_tensor(p).reshape(-1) for p in ps]).float()

    class C(fl.client.NumPyClient):
        def fit(self, parameters, config):
            set_flat(model, to_vec(parameters))
            local_train(model, X, y, epochs=epochs, seed=seed * 1000 + int(config.get("round", 0)) * 10 + cid)
            return [get_flat(model).numpy()], len(X), {}

        def evaluate(self, parameters, config):
            return 0.0, len(X), {}

    fl.client.start_client(server_address=f"127.0.0.1:{port}", client=C().to_client())


def run_server(K, rounds, port, dataset, seed, alpha, out):
    import flwr as fl
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
    from fedsynai.model import MLP, set_flat, get_flat
    from fedsynai.metrics import evaluate
    prep, _ = _shards(dataset, seed, K, alpha)
    torch.manual_seed(seed)
    model = MLP(prep.n_features)
    hist = []

    def eval_fn(rnd, params, cfg):
        set_flat(model, torch.as_tensor(np.asarray(params[0])).float())
        m = evaluate(model, prep.X_test, prep.y_test); hist.append({"round": rnd, **m})
        return 1 - m["accuracy"], m

    class S(fl.server.strategy.FedAvg):          # clients ship FULL weights -> FedAvg of weights (== of updates)
        pass

    strat = S(fraction_fit=1.0, fraction_evaluate=0.0, min_fit_clients=K, min_available_clients=K,
              initial_parameters=ndarrays_to_parameters([get_flat(model).numpy()]), evaluate_fn=eval_fn,
              on_fit_config_fn=lambda r: {"round": r})
    fl.server.start_server(server_address=f"127.0.0.1:{port}", config=fl.server.ServerConfig(num_rounds=rounds), strategy=strat)
    json.dump(hist, open(out, "w"))


def launch(K=4, rounds=8, dataset="adult", seed=42, alpha=0.5, epochs=2, port=8089, out="results/flower_run.json"):
    ctx = mp.get_context("spawn")
    srv = ctx.Process(target=run_server, args=(K, rounds, port, dataset, seed, alpha, out))
    srv.start(); time.sleep(6)
    cls = [ctx.Process(target=run_client, args=(c, K, port, dataset, seed, alpha, epochs)) for c in range(K)]
    t0 = time.time()
    for c in cls: c.start()
    srv.join(timeout=1800)
    for c in cls: c.join(timeout=30)
    for p in cls + [srv]:
        if p.is_alive(): p.terminate()
    hist = json.load(open(out)) if os.path.exists(out) else []
    return {"rounds": rounds, "clients": K, "alpha": alpha, "seconds": time.time() - t0, "history": hist}
