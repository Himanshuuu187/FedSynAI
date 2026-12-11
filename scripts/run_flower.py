import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fedsynai.flower_run import launch
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--clients", type=int, default=4); a.add_argument("--rounds", type=int, default=8)
    a.add_argument("--dataset", default="adult"); a.add_argument("--alpha", type=float, default=0.5); a.add_argument("--iid", action="store_true")
    a = a.parse_args()
    r = launch(a.clients, a.rounds, a.dataset, alpha=None if a.iid else a.alpha, out=os.path.join("results", "flower_run.json"))
    json.dump(r, open(os.path.join("results", "flower_summary.json"), "w"))
    print(json.dumps({k: v for k, v in r.items() if k != "history"}), "\nfinal:", r["history"][-1] if r["history"] else None)
