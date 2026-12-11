import os, pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(os.path.dirname(__file__), "..", "models", "fedsynai_adult.pt")),
                                reason="run scripts/train_final.py first")
from deploy.api import app
c = TestClient(app)
REC = {"age": 45, "educational-num": 14, "hours-per-week": 50, "occupation": "Exec-managerial",
       "marital-status": "Married-civ-spouse", "relationship": "Husband"}


def test_health_and_card():
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/model-info").json()["metrics_test"]["auc"] > 0.85


def test_predict_and_ordering():
    hi = c.post("/predict", json=REC).json()
    lo = c.post("/predict", json={**REC, "age": 19, "educational-num": 7, "hours-per-week": 15,
                                  "occupation": "Other-service", "marital-status": "Never-married", "relationship": "Own-child"}).json()
    assert 0 <= lo["probability_over_50k"] < hi["probability_over_50k"] <= 1


def test_batch_and_validation():
    assert len(c.post("/predict/batch", json=[REC, REC]).json()) == 2
    assert c.post("/predict", json={**REC, "age": 5}).status_code == 422
