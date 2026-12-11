"""Train the deployable FedSynAI model (Adult) and export model + preprocessing + model card to models/."""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["FEDSYNAI_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, joblib, numpy as np
from fedsynai.data import prepare, partition
from fedsynai.fl import train_federated
from fedsynai.fedgen import train_federated_generator
from fedsynai.metrics import evaluate, fairness, predict_proba

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
os.makedirs(OUT, exist_ok=True)
prep = prepare("adult", 42)
parts = partition(prep.y_train, 4, 0.5, 42)
gen, _ = train_federated_generator(prep, parts, rounds=20, seed=42)
Xs, ys = gen.sample(8000, prep.pos_rate, seed=141)
model, hist, info = train_federated(prep, parts, rounds=25, seed=42, server_syn=(Xs, ys), weighting="uniform")
m = evaluate(model, prep.X_test, prep.y_test)
p = predict_proba(model, prep.X_test)
card = {"name": "FedSynAI-Adult", "version": "1.0.0", "trained": time.strftime("%Y-%m-%d"),
        "task": "Predict whether annual income exceeds $50K (UCI Adult)",
        "training": "Federated learning across 4 non-IID simulated clients (Dirichlet alpha=0.5) with server-side "
                    "synthetic calibration from a federated conditional VAE; raw records never pooled.",
        "metrics_test": m, "n_features": prep.n_features, "communication_mb": info["comm_bytes"] / 1e6,
        "fairness": {k: fairness(prep.y_test, p, f(prep.df_test)) for k, f in prep.spec.sensitive.items()},
        "intended_use": "Research/demo of privacy-preserving collaborative learning. Not for real credit or hiring decisions.",
        "limitations": "Trained on 1994 US census data; shows demographic disparities (see fairness); no DP guarantee in this build "
                       "(DP variants are evaluated in the experiment suite)."}
torch.save({"state": model.state_dict(), "n_features": prep.n_features, "hidden": (128, 64)}, os.path.join(OUT, "fedsynai_adult.pt"))
joblib.dump({"transformer": prep.transformer, "spec_columns": prep.spec.numeric + prep.spec.categorical}, os.path.join(OUT, "preprocess.joblib"))
json.dump(card, open(os.path.join(OUT, "model_card.json"), "w"), indent=2)
print(json.dumps(card["metrics_test"], indent=1))
