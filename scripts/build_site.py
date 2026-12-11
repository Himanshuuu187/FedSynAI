"""Aggregate experiment results (+ export the deployed model for in-browser inference) into site/data.json."""
import json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
R = os.path.join(ROOT, "results"); M = os.path.join(ROOT, "models"); OUT = os.path.join(ROOT, "site"); os.makedirs(OUT, exist_ok=True)
load = lambda p: json.load(open(p)) if os.path.exists(p) else None


def ms(v):
    v = [x for x in v if x is not None]
    return {"m": float(np.mean(v)), "s": float(np.std(v)) if len(v) > 1 else 0.0, "n": len(v)} if v else None


def agg_runs(runs):
    ids = list(dict.fromkeys(r["id"] for r in runs)); out = {}
    for i in ids:
        rs = [r for r in runs if r["id"] == i]
        a = {"desc": rs[0]["desc"], "n": len(rs)}
        for k in ("accuracy", "f1", "auc", "bal_acc", "epsilon", "epsilon_total", "comm_mb", "seconds", "secagg_max_prob_diff"):
            a[k] = ms([r.get(k) for r in rs])
        H = [r["history"] for r in rs if r.get("history")]
        if H:
            L = min(len(h) for h in H)
            a["history"] = [{"round": H[0][t]["round"], **{k: float(np.mean([h[t][k] for h in H])) for k in ("accuracy", "f1", "auc")}} for t in range(L)]
        fs = [r["fairness"] for r in rs if r.get("fairness")]
        if fs:
            a["fairness"] = {g: {k: float(np.nanmean([f[g][k] for f in fs])) for k in fs[0][g]} for g in fs[0]}
        out[i] = a
    return out


def main_block(st):
    return {"partition": st["partition"], "agg": agg_runs(st["runs"]), "alpha": st.get("alpha"), "rounds": st.get("rounds")} if st else None


data = {"meta": {"version": "1.0.0"}}
data["main"] = main_block(load(f"{R}/stage_main.json"))
ds = load(f"{R}/stage_datasets.json")
data["datasets"] = {k: main_block(v) for k, v in ds.items()} if ds else None
al = load(f"{R}/stage_alpha.json")
if al:
    rows = {}
    for r in al["runs"]:
        rows.setdefault(str(r["alpha"]), {}).setdefault(r["id"], []).append(r)
    data["alpha"] = [{"alpha": a, **{k: {m: float(np.mean([x[m] for x in v])) for m in ("accuracy", "f1", "auc")} for k, v in d.items()}} for a, d in rows.items()]
sc = load(f"{R}/stage_scale.json")
if sc:
    data["scale"] = [{k: r[k] for k in ("id", "clients", "split", "accuracy", "f1", "auc", "comm_mb", "seconds")} for r in sc["runs"]]
rb = load(f"{R}/stage_robust.json")
if rb:
    rows = {}
    for r in rb["runs"]:
        rows.setdefault((r["scenario"], r["id"]), []).append(r)
    data["robust"] = [{"scenario": s, "aggregator": a, "accuracy": float(np.mean([x["accuracy"] for x in v])), "f1": float(np.mean([x["f1"] for x in v])),
                       "auc": float(np.mean([x["auc"] for x in v]))} for (s, a), v in rows.items()]
pv = load(f"{R}/stage_privacy.json")
if pv:
    gi = pv["gradient_inversion"]
    data["privacy"] = {"mia": pv["mia"], "synthetic": pv["synthetic"], "real_reference_auc": pv.get("real_reference_auc"),
                       "sample_records": pv.get("sample_records"), "gi": gi}
data["flower"] = load(f"{R}/flower_summary.json")
card = load(f"{M}/model_card.json")
data["card"] = card
# ---- export deployed model for in-browser inference ----
if card and os.path.exists(f"{M}/fedsynai_adult.pt"):
    import torch, joblib
    ck = torch.load(f"{M}/fedsynai_adult.pt", map_location="cpu", weights_only=False)
    pre = joblib.load(f"{M}/preprocess.joblib")["transformer"]
    sd = {k: v.numpy() for k, v in ck["state"].items()}
    r = lambda a: np.round(a, 5).tolist()
    lin = [k[:-7] for k in sd if k.endswith(".weight")]
    num, logn, cat = pre.named_transformers_["num"], pre.named_transformers_["logn"][-1], pre.named_transformers_["cat"]
    cols = {n: c for n, _, c in pre.transformers_ if n != "remainder"}
    data["model"] = {"layers": [{"W": r(sd[l + ".weight"]), "b": r(sd[l + ".bias"])} for l in lin],
                     "plain": {"cols": list(cols["num"]), "mean": r(num.mean_), "scale": r(num.scale_)},
                     "log": {"cols": list(cols["logn"]), "mean": r(logn.mean_), "scale": r(logn.scale_)},
                     "cat": {"cols": list(cols["cat"]), "cats": [list(c) for c in cat.categories_]}}
json.dump(data, open(f"{OUT}/data.json", "w"), separators=(",", ":"))
print("site/data.json", os.path.getsize(f"{OUT}/data.json") // 1024, "KB; sections:", [k for k, v in data.items() if v])
