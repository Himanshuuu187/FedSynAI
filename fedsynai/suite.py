"""Full experiment suite (stages run independently -> results/stage_<name>.json, merged by merge_results())."""
from __future__ import annotations
import json, os, time, warnings
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
from .data import prepare, partition, describe_partition
from .fl import train_federated, train_centralized, local_train
from .model import MLP
from .metrics import predict_proba, scores, fairness
from .fedgen import train_federated_generator
from . import attacks, synth
from .privacy import epsilon_dpsgd

RES = os.path.join(os.path.dirname(__file__), "..", "results")
DP_LR = 3e-3


def _mlflow(stage, rec, params):
    try:
        import mlflow
        mlflow.set_tracking_uri("file:" + os.path.abspath(os.path.join(RES, "..", "mlruns")))
        mlflow.set_experiment("FedSynAI-" + stage)
        with mlflow.start_run(run_name=f"{rec['id']}-s{rec.get('seed', 0)}"):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({k: v for k, v in rec.items() if isinstance(v, (int, float)) and v == v and v != float("inf")})
            for h in rec.get("history", []):
                mlflow.log_metrics({"round_f1": h["f1"], "round_auc": h["auc"], "round_acc": h["accuracy"]}, step=h["round"])
    except Exception:
        pass


def record(stage, prep, rid, desc, model, hist, info=None, seed=0, params=None, fair=True):
    p = predict_proba(model, prep.X_test)
    rec = {"id": rid, "desc": desc, "seed": seed, **scores(prep.y_test, p), "history": hist}
    if info:
        rec["comm_mb"] = info["comm_bytes"] / 1e6; rec["seconds"] = info["seconds"]
        if "epsilon" in info: rec["epsilon"] = info["epsilon"]
    if fair and prep.spec.sensitive:
        rec["fairness"] = {k: fairness(prep.y_test, p, f(prep.df_test)) for k, f in prep.spec.sensitive.items()}
    _mlflow(stage, rec, params or {})
    return rec


def unit(name, fn):
    """Run fn() once and cache its JSON result in results/cache/<name>.json (stages resume after a restart)."""
    p = os.path.join(RES, "cache", name + ".json")
    if os.path.exists(p):
        return json.load(open(p))
    r = fn()
    os.makedirs(os.path.dirname(p), exist_ok=True); json.dump(r, open(p, "w"))
    return r


def save(stage, obj):
    os.makedirs(RES, exist_ok=True)
    json.dump(obj, open(os.path.join(RES, f"stage_{stage}.json"), "w"), indent=1)


def gen_pool(prep, parts, seed, rounds=20, dp=None, n=8000):
    g, eps = train_federated_generator(prep, parts, rounds=rounds, dp=dp, seed=seed)
    Xs, ys = g.sample(n, prep.pos_rate, seed=seed + 99)
    return g, (Xs, ys), eps


# ================================================================================================= MAIN
def _main_seed(dataset, seed, dp_seeds, alpha, rounds, bs, gen_rounds, tag, log):
    t0 = time.time(); log(f"[{tag}] seed {seed}")
    runs = []
    prep = prepare(dataset, seed)
    iid = partition(prep.y_train, 4, None, seed); non = partition(prep.y_train, 4, alpha, seed)
    part = {"iid": describe_partition(iid, prep.y_train).to_dict("records"),
            "noniid": describe_partition(non, prep.y_train).to_dict("records"),
            "train_rows": len(prep.y_train), "test_rows": len(prep.y_test), "n_features": prep.n_features}
    kw = dict(rounds=rounds, bs=bs, seed=seed)
    R = lambda *a, **k: runs.append(record(tag, prep, *a, seed=seed, **k))
    m, h = train_centralized(prep, epochs=rounds, bs=bs, seed=seed); R("E1", "Centralized (upper bound)", m, h)
    m, h, i = train_federated(prep, iid, **kw); R("E2", "FedAvg, IID", m, h, i)
    m, h, i = train_federated(prep, non, **kw); R("E3a", "FedAvg, non-IID", m, h, i)
    m, h, i = train_federated(prep, non, algo="fedprox", mu=0.05, **kw); R("E3b", "FedProx, non-IID", m, h, i)
    m3c, h, i = train_federated(prep, non, weighting="uniform", **kw); R("E3c", "FedAvg uniform weights, non-IID", m3c, h, i)
    g, (Xs, ys), _ = gen_pool(prep, non, seed, gen_rounds)
    n = int(np.mean([len(x) for x in non]))
    ex = [g.sample(n // 2, prep.pos_rate, seed=seed * 10 + k) for k in range(4)]
    m, h, i = train_federated(prep, non, extra=ex, **kw); R("E5a", "FedSynAI-A: client-side synthetic augmentation", m, h, i)
    m, h, i = train_federated(prep, non, server_syn=(Xs, ys), **kw); R("E5b", "FedSynAI-B: server synthetic calibration", m, h, i)
    m5c, h, i = train_federated(prep, non, server_syn=(Xs, ys), weighting="uniform", **kw)
    R("E5c", "FedSynAI-C: server calibration + uniform weights", m5c, h, i)
    ms_, h, i = train_federated(prep, non, secure=True, server_syn=(Xs, ys), weighting="uniform", **kw)
    rec = record(tag, prep, "E6", "FedSynAI-C + secure aggregation (X25519 pairwise masks)", ms_, h, i, seed=seed)
    rec["secagg_max_prob_diff"] = float(np.abs(predict_proba(ms_, prep.X_test) - predict_proba(m5c, prep.X_test)).max())
    runs.append(rec)
    if seed in dp_seeds:
        for eps in (1, 3, 8):
            m, h, i = train_federated(prep, non, dp={"mode": "dpsgd", "eps": eps, "clip": 1.0}, lr=DP_LR, **kw)
            R(f"E4-eps{eps}", f"FedAvg + DP-SGD (eps={eps}), non-IID", m, h, i)
        gd, (Xd, yd), eg = gen_pool(prep, non, seed, 10, dp={"eps": 4, "clip": 1.0})
        m, h, i = train_federated(prep, non, server_syn=(Xd, yd), **kw)
        R("E5d", f"FedSynAI-B with DP generator (eps={eg:.1f})", m, h, i)
        m, h, i = train_federated(prep, non, server_syn=(Xd, yd), weighting="uniform", secure=True,
                                  dp={"mode": "dpsgd", "eps": 4, "clip": 1.0}, lr=DP_LR, **kw)
        rec = record(tag, prep, "FULL", "FedSynAI full: DP generator + DP-SGD + SecAgg + server calibration", m, h, i, seed=seed)
        rec["epsilon_total"] = float(i["epsilon"] + eg); rec["epsilon_generator"] = float(eg)
        runs.append(rec)
    log(f"[{tag}] seed {seed} done in {time.time()-t0:.0f}s")
    return {"runs": runs, "partition": part}


def stage_main(dataset="adult", seeds=(0, 1), dp_seeds=(0,), alpha=0.5, rounds=15, bs=128, gen_rounds=20,
               tag="main", log=print):
    out = {"dataset": dataset, "alpha": alpha, "rounds": rounds, "runs": [], "partition": {}}
    for seed in seeds:
        u = unit(f"{tag}_s{seed}", lambda: _main_seed(dataset, seed, dp_seeds, alpha, rounds, bs, gen_rounds, tag, log))
        out["runs"] += u["runs"]; out["partition"] = out["partition"] or u["partition"]
        save(tag, out)
    return out


# ================================================================================================= ALPHA sweep
def stage_alpha(seeds=(0,), alphas=(0.1, 0.3, 0.5, 1.0, 5.0, None), rounds=15, log=print):
    out = {"runs": []}
    for seed in seeds:
        prep = prepare("adult", seed)
        for a in alphas:
            def one(a=a):
                parts = partition(prep.y_train, 4, a, seed, min_size=100)
                g, (Xs, ys), _ = gen_pool(prep, parts, seed, 15); rs = []
                for rid, kw in (("FedAvg", {}), ("FedSynAI", {"server_syn": (Xs, ys), "weighting": "uniform"})):
                    m, h, i = train_federated(prep, parts, rounds=rounds, seed=seed, **kw)
                    rs.append({**record("alpha", prep, rid, rid, m, h, i, seed=seed, fair=False), "alpha": "IID" if a is None else a, "history": []})
                return rs
            out["runs"] += unit(f"alpha_s{seed}_{a}", one)
            log(f"[alpha] seed {seed} alpha {a}"); save("alpha", out)
    return out


# ================================================================================================= SCALE
def stage_scale(seeds=(0,), clients=(4, 8, 12), rounds=12, log=print):
    out = {"runs": []}
    for seed in seeds:
        prep = prepare("adult", seed)
        for K in clients:
            for a in (None, 0.5):
                def one(K=K, a=a):
                    parts = partition(prep.y_train, K, a, seed, min_size=100)
                    g, (Xs, ys), _ = gen_pool(prep, parts, seed, 12); rs = []
                    for rid, kw in (("FedAvg", {}), ("FedSynAI", {"server_syn": (Xs, ys), "weighting": "uniform"})):
                        m, h, i = train_federated(prep, parts, rounds=rounds, seed=seed, **kw)
                        rs.append({**record("scale", prep, rid, rid, m, h, i, seed=seed, fair=False),
                                   "clients": K, "split": "IID" if a is None else "non-IID", "history": []})
                    return rs
                out["runs"] += unit(f"scale_s{seed}_{K}_{a}", one)
                log(f"[scale] K={K} alpha={a}"); save("scale", out)
    return out


# ================================================================================================= ROBUST
def stage_robust(seeds=(0,), K=10, rounds=12, log=print):
    out = {"runs": []}
    for seed in seeds:
        prep = prepare("adult", seed)
        parts = partition(prep.y_train, K, 5.0, seed, min_size=100)
        scenarios = {"no attack": None,
                     "2/10 label-flip": {"clients": [0, 1], "attack": "labelflip", "boost": 1.0},
                     "2/10 sign-flip x5": {"clients": [0, 1], "attack": "signflip", "boost": 5.0}}
        for sname, mal in scenarios.items():
            def one(sname=sname, mal=mal):
                rs = []
                for agg in ("fedavg", "median", "trimmed"):
                    m, h, i = train_federated(prep, parts, rounds=rounds, seed=seed, aggregator=agg, malicious=mal)
                    rs.append({**record("robust", prep, agg, agg, m, h, i, seed=seed, fair=False), "scenario": sname, "history": []})
                return rs
            out["runs"] += unit(f"robust_s{seed}_{sname}", one)
            log(f"[robust] seed {seed} {sname}"); save("robust", out)
    return out


# ================================================================================================= PRIVACY (attacks + generators)
def stage_privacy(seed=0, rounds=15, ctgan_epochs=25, log=print):
    prep = prepare("adult", seed)
    non = partition(prep.y_train, 4, 0.5, seed)
    out = {"mia": [], "synthetic": [], "gradient_inversion": None}
    kw = dict(rounds=rounds, seed=seed)

    def mia_one(name, fn):
        def run():
            model, Xm, ym, ep = fn()
            r = attacks.shadow_mia(prep, model, Xm, ym, prep.X_test, prep.y_test, shadow_epochs=ep, n_shadow=6, seed=seed)
            log(f"[privacy] MIA {name}: {r}"); return {"model": name, **r}
        return unit("mia_" + name.replace(" ", "_").replace("(", "").replace(")", "").replace("=", ""), run)

    def local():
        idx = non[1]; m = MLP(prep.n_features); local_train(m, prep.X_train[idx], prep.y_train[idx], epochs=60, seed=seed)
        return m, prep.X_train[idx], prep.y_train[idx], 60
    out["mia"].append(mia_one("Local-only (one client, 60 epochs)", local))
    out["mia"].append(mia_one("Centralized", lambda: (train_centralized(prep, epochs=rounds, seed=seed)[0], prep.X_train, prep.y_train, 20)))
    out["mia"].append(mia_one("FedAvg (no privacy)", lambda: (train_federated(prep, non, **kw)[0], prep.X_train, prep.y_train, 20)))
    for eps in (8, 1):
        out["mia"].append(mia_one(f"FedAvg + DP-SGD (eps={eps})", lambda eps=eps: (
            train_federated(prep, non, dp={"mode": "dpsgd", "eps": eps, "clip": 1.0}, lr=DP_LR, **kw)[0], prep.X_train, prep.y_train, 20)))
    save("privacy", out)

    def gi():
        log("[privacy] gradient inversion")
        m3, _, _ = train_federated(prep, non, **kw)
        r = attacks.run_gradient_inversion(prep, m3, n_victims=20, batch_sizes=(1, 4, 16), seed=seed, steps=250)
        r["feature_names"] = prep.feature_names; r["cat_groups"] = prep.cat_groups
        return r
    out["gradient_inversion"] = unit("gi", gi); save("privacy", out)

    def synth_all():
        res = {"synthetic": [], "sample_records": None}
        real = prep.df_train
        base = LogisticRegression(max_iter=400).fit(prep.X_train, prep.y_train)
        res["real_reference_auc"] = float(roc_auc_score(prep.y_test, base.predict_proba(prep.X_test)[:, 1]))

        def eval_syn(name, X, df, y, note=""):
            clf = LogisticRegression(max_iter=400).fit(X, y)
            tstr = roc_auc_score(prep.y_test, clf.predict_proba(prep.X_test)[:, 1])
            fid = synth.fidelity(real, df, prep.spec)
            mi = attacks.dcr_mia(X, prep.X_train, prep.X_test, seed=seed)
            res["synthetic"].append({"generator": name, "fidelity": fid["overall"], "tstr_auc": float(tstr), "dcr_mia_auc": mi["auc"],
                                     "note": note, "per_column": fid["per_column"]})
            log(f"[privacy] synthetic {name}: fid {fid['overall']:.3f} tstr {tstr:.3f} mia {mi['auc']:.3f}")
        for name, dp in (("Federated VAE (no DP)", None), ("Federated VAE + DP (eps=8)", {"eps": 8, "clip": 1.0})):
            g, e = train_federated_generator(prep, non, rounds=20 if dp is None else 10, dp=dp, seed=seed)
            X, y = g.sample(12000, prep.pos_rate, seed=7)
            df = synth.clip_to_train_range(g.to_dataframe(X, y), real, prep.spec)
            eval_syn(name, X, df, y, f"eps={e:.1f}" if e else "no DP")
            if dp is None:
                res["sample_records"] = df.head(12).to_dict("records")
        dfs = []
        for k, idx in enumerate(non):
            gc = synth.fit_ctgan(prep.df_train.iloc[idx], prep.spec, epochs=ctgan_epochs, seed=seed + k)
            dfs.append(gc.sample(3000))
        allc = pd.concat(dfs, ignore_index=True)
        Xc = prep.transformer.transform(allc[prep.spec.numeric + prep.spec.categorical]).astype(np.float32)
        eval_syn("Local CTGAN per client (pooled)", Xc, allc, (allc[prep.spec.target] == prep.spec.positive).astype(int).to_numpy(), "no collaboration")
        return res
    sy = unit("synth", synth_all)
    out["synthetic"], out["sample_records"], out["real_reference_auc"] = sy["synthetic"], sy["sample_records"], sy["real_reference_auc"]
    save("privacy", out)
    return out


# ================================================================================================= DATASETS
def stage_datasets(log=print):
    out = {}
    for ds, kw in (("credit", dict(rounds=20, bs=64, gen_rounds=25)), ("diabetes", dict(rounds=25, bs=32, gen_rounds=30))):
        r = stage_main(ds, seeds=(0, 1), dp_seeds=(0,), alpha=0.5, tag="ds_" + ds, log=log, **kw)
        out[ds] = r
    save("datasets", out)
    return out


def merge_results():
    merged = {"meta": {"generated": time.strftime("%Y-%m-%d %H:%M"), "version": "1.0.0"}}
    for f in sorted(os.listdir(RES)):
        if f.startswith("stage_") and f.endswith(".json"):
            merged[f[6:-5]] = json.load(open(os.path.join(RES, f)))
    json.dump(merged, open(os.path.join(RES, "results.json"), "w"))
    return merged
