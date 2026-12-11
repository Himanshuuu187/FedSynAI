# FedSynAI v1.0 — Privacy-Preserving Collaborative AI (BAI506 mini project)

Federated learning + federated synthetic-data generation + secure aggregation + differential privacy,
with attacks, fairness checks, a FastAPI service and a web simulator for the panel.

## Headline results (Adult income, 4 clients, label-skew α=0.3)
| Run | Acc | F1 | AUC |
|---|---|---|---|
| E1 Centralized (upper bound) | 0.853 | 0.682 | 0.908 |
| E2 FedAvg, IID | 0.850 | 0.679 | 0.907 |
| E3a FedAvg, non-IID | 0.838 | 0.578 | 0.900 |
| E5c FedSynAI (server synthetic calibration) | 0.847 | 0.664 | 0.903 |
| E6 FedSynAI + secure aggregation | 0.847 | 0.664 | 0.903 |
| E4 FedAvg + DP-SGD (ε=8) | 0.838 | 0.583 | 0.900 |
| FULL (DP generator + DP-SGD + SecAgg + calibration, ε≈8, 1 seed) | 0.832 | 0.659 | 0.890 |

Accuracy is near the MLP ceiling (~0.85); a gradient-boosting reference reaches 0.867. The gain of FedSynAI is on the
minority-class F1 under skewed clients (0.578 → 0.664).

## Run
```
pip install -r requirements.txt
python scripts/train_final.py          # exports models/ (deployed model)
python scripts/run_stage.py main       # also: alpha scale robust privacy datasets merge
python scripts/build_site.py           # -> site/data.json
python -m http.server -d site 8000     # web simulator (site/index.html)
streamlit run app.py                   # live Streamlit demo
python scripts/run_flower.py --iid     # real Flower gRPC server + 4 client processes
uvicorn deploy.api:app --port 8080     # inference API (/health /predict /predict/batch)
docker compose up --build              # containerised API
pytest -q                              # 14 tests
```

## Honest limitations
- Clients are simulated on one machine (Flower run uses local processes, not multiple hosts).
- Secure aggregation assumes no dropout; robust aggregation (median/trimmed mean) is incompatible with it.
- DP at ε≈8 works on Adult but fails on the small Credit and Diabetes datasets.
- α=0.1 extreme skew collapses both FedAvg and FedSynAI.
- Federated CVAE used instead of CTAB-GAN+; CTGAN only as a per-client baseline.
- DP and FULL results use a single seed; others use 2.
- Docker files and CI were written but not executed here. Fairness gaps are inherited from the data.
