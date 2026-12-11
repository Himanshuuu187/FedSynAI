"""FedSynAI inference service (FastAPI).   uvicorn deploy.api:app --host 0.0.0.0 --port 8000"""
from __future__ import annotations
import json, os, sys
from typing import List
import joblib, numpy as np, pandas as pd, torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from fedsynai.model import MLP

MODELS = os.environ.get("FEDSYNAI_MODELS", os.path.join(ROOT, "models"))
app = FastAPI(title="FedSynAI inference API", version="1.0.0",
              description="Income-class prediction from a model trained with privacy-preserving federated learning.")
_state = {}


def _load():
    if _state:
        return _state
    ck = torch.load(os.path.join(MODELS, "fedsynai_adult.pt"), map_location="cpu", weights_only=False)
    m = MLP(ck["n_features"], tuple(ck["hidden"])); m.load_state_dict(ck["state"]); m.eval()
    pre = joblib.load(os.path.join(MODELS, "preprocess.joblib"))
    card = json.load(open(os.path.join(MODELS, "model_card.json")))
    _state.update(model=m, pre=pre["transformer"], cols=pre["spec_columns"], card=card)
    return _state


class Person(BaseModel):
    age: float = Field(..., ge=16, le=100, examples=[39])
    educational_num: float = Field(..., alias="educational-num", ge=1, le=16, examples=[13])
    capital_gain: float = Field(0, alias="capital-gain", ge=0)
    capital_loss: float = Field(0, alias="capital-loss", ge=0)
    hours_per_week: float = Field(..., alias="hours-per-week", ge=1, le=99, examples=[40])
    workclass: str = "Private"
    education: str = "Bachelors"
    marital_status: str = Field("Never-married", alias="marital-status")
    occupation: str = "Prof-specialty"
    relationship: str = "Not-in-family"
    race: str = "White"
    gender: str = "Male"
    native_country: str = Field("United-States", alias="native-country")
    model_config = {"populate_by_name": True}


def _df(people: List[Person]) -> pd.DataFrame:
    return pd.DataFrame([p.model_dump(by_alias=True) for p in people])


def _predict(people: List[Person]):
    st = _load()
    df = _df(people)[st["cols"]]
    X = torch.as_tensor(st["pre"].transform(df).astype(np.float32))
    with torch.no_grad():
        p = torch.sigmoid(st["model"](X)).numpy()
    return [{"probability_over_50k": float(v), "prediction": ">50K" if v >= 0.5 else "<=50K"} for v in p]


@app.get("/health")
def health():
    _load(); return {"status": "ok", "model": _state["card"]["name"], "version": _state["card"]["version"]}


@app.get("/model-info")
def model_info():
    return _load()["card"]


@app.post("/predict")
def predict(person: Person):
    return _predict([person])[0]


@app.post("/predict/batch")
def predict_batch(people: List[Person]):
    if not 0 < len(people) <= 1000:
        raise HTTPException(422, "send between 1 and 1000 records")
    return _predict(people)
