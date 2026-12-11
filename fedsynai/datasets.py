"""Dataset registry. Each dataset is a DatasetSpec describing columns, target and sensitive attributes."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


@dataclass
class DatasetSpec:
    name: str
    title: str
    domain: str
    numeric: list
    categorical: list
    target: str
    positive: str                       # value of the positive class
    loader: callable = None
    log_cols: list = field(default_factory=list)    # heavy-tailed numerics -> log1p before scaling
    sensitive: dict = field(default_factory=dict)   # {name: callable(df)->bool array "privileged group"}

    @property
    def columns(self):
        return self.numeric + self.categorical + [self.target]

    def load(self) -> pd.DataFrame:
        df = self.loader()
        return df[self.columns].dropna().reset_index(drop=True)


def _adult():
    df = pd.read_csv(os.path.join(DATA_DIR, "adult.csv"), skipinitialspace=True).replace("?", np.nan)
    df["income"] = df["income"].astype(str).str.strip().str.rstrip(".")
    return df


def _credit():
    df = pd.read_csv(os.path.join(DATA_DIR, "credit.csv"))
    df["Status"] = df["Status"].map({"bad": "default", "good": "repaid"})
    return df


def _diabetes():
    cols = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi", "pedigree", "age", "outcome"]
    df = pd.read_csv(os.path.join(DATA_DIR, "diabetes.csv"), header=None, names=cols)
    for c in ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]:   # 0 = missing in this dataset
        df[c] = df[c].replace(0, np.nan)
        df[c] = df[c].fillna(df[c].median())
    df["outcome"] = df["outcome"].map({1: "diabetic", 0: "healthy"})
    return df


REGISTRY = {
    "adult": DatasetSpec(
        "adult", "UCI Adult (income >50K)", "Finance / census",
        ["age", "educational-num", "capital-gain", "capital-loss", "hours-per-week"],
        ["workclass", "education", "marital-status", "occupation", "relationship", "race", "gender", "native-country"],
        "income", ">50K", _adult, log_cols=["capital-gain", "capital-loss"],
        sensitive={"gender": lambda d: (d["gender"] == "Male").to_numpy(), "race": lambda d: (d["race"] == "White").to_numpy()}),
    "credit": DatasetSpec(
        "credit", "Credit Scoring (loan default)", "Banking / credit risk",
        ["Seniority", "Time", "Age", "Expenses", "Income", "Assets", "Debt", "Amount", "Price"],
        ["Home", "Marital", "Records", "Job"],
        "Status", "default", _credit, log_cols=["Income", "Assets", "Debt", "Amount", "Price", "Expenses"],
        sensitive={"age>=40": lambda d: (d["Age"] >= 40).to_numpy()}),
    "diabetes": DatasetSpec(
        "diabetes", "Pima Diabetes (diagnosis)", "Healthcare",
        ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi", "pedigree", "age"], [],
        "outcome", "diabetic", _diabetes),
}


def get(name: str) -> DatasetSpec:
    return REGISTRY[name]
