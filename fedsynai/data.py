"""Preprocessing + client partitioning (IID / Dirichlet label-skew non-IID) for any registered dataset."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from .datasets import DatasetSpec, get


def _log1p_clip(a):
    return np.log1p(np.clip(a, 0, None))


@dataclass
class Prepared:
    spec: DatasetSpec
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_aux: np.ndarray            # attacker-side auxiliary data (disjoint from clients and test)
    y_aux: np.ndarray
    df_train: pd.DataFrame
    df_test: pd.DataFrame
    transformer: ColumnTransformer
    feature_names: list
    n_features: int
    n_numeric: int
    cat_groups: list = field(default_factory=list)   # [(start, end)] slices of one-hot blocks in feature space

    @property
    def pos_rate(self):
        return float(self.y_train.mean())


def prepare(dataset="adult", seed: int = 42, test_size: float = 0.2, aux_size: float = 0.1, max_rows=None) -> Prepared:
    spec = get(dataset) if isinstance(dataset, str) else dataset
    df = spec.load()
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed).reset_index(drop=True)
    rest, te = train_test_split(df, test_size=test_size, stratify=df[spec.target], random_state=seed)
    tr, aux = train_test_split(rest, test_size=aux_size / (1 - test_size), stratify=rest[spec.target], random_state=seed)
    tr, te, aux = [d.reset_index(drop=True) for d in (tr, te, aux)]
    log = lambda: FunctionTransformer(_log1p_clip, feature_names_out="one-to-one")
    steps = [("num", StandardScaler(), [c for c in spec.numeric if c not in spec.log_cols])]
    if spec.log_cols:
        steps.append(("logn", make_pipeline(log(), StandardScaler()), spec.log_cols))
    if spec.categorical:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), spec.categorical))
    ct = ColumnTransformer(steps).fit(tr)
    f = lambda d: ct.transform(d).astype(np.float32)
    y = lambda d: (d[spec.target] == spec.positive).to_numpy().astype(np.float32)
    names = list(ct.get_feature_names_out())
    groups, start = [], len(spec.numeric)   # numeric block = plain + log columns
    if spec.categorical:
        for cats in ct.named_transformers_["cat"].categories_:
            groups.append((start, start + len(cats))); start += len(cats)
    return Prepared(spec, f(tr), y(tr), f(te), y(te), f(aux), y(aux), tr, te, ct, names, len(names), len(spec.numeric), groups)


def partition(y: np.ndarray, n_clients: int = 4, alpha=None, seed: int = 42, min_size=None):
    """List of index arrays. alpha=None -> IID; small alpha -> strong label skew (Dirichlet protocol)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    min_size = min_size or max(30, int(0.5 * len(y) / n_clients))   # every client keeps at least half the average share
    if alpha is None:
        rng.shuffle(idx)
        return [np.sort(a) for a in np.array_split(idx, n_clients)]
    for _ in range(1000):
        parts = [[] for _ in range(n_clients)]
        for c in np.unique(y):
            ci = idx[y == c]; rng.shuffle(ci)
            p = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(p) * len(ci)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(ci, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p)) for p in parts]
    raise RuntimeError("could not build a valid partition; raise alpha or lower n_clients")


def describe_partition(parts, y) -> pd.DataFrame:
    return pd.DataFrame([{"client": f"Client {i+1}", "rows": len(p), "positive_rate": float(y[p].mean())}
                         for i, p in enumerate(parts)])
