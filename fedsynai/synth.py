"""CTGAN baseline (per-client, local generators) + dataset-agnostic fidelity / utility metrics."""
from __future__ import annotations
import warnings
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
warnings.filterwarnings("ignore")


def fit_ctgan(df: pd.DataFrame, spec, epochs=25, seed=0, batch_size=500):
    from ctgan import CTGAN
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    g = CTGAN(epochs=epochs, batch_size=batch_size, verbose=False, pac=10)
    g.fit(df, discrete_columns=spec.categorical + [spec.target])
    return g


def fidelity(real: pd.DataFrame, syn: pd.DataFrame, spec) -> dict:
    """Column-wise: 1-KS for numerics, 1-TVD for categoricals (1.0 = identical marginal)."""
    cols = {}
    for c in spec.numeric:
        cols[c] = 1 - ks_2samp(real[c], syn[c]).statistic
    for c in spec.categorical:
        pr = real[c].value_counts(normalize=True); ps = syn[c].value_counts(normalize=True)
        idx = pr.index.union(ps.index)
        cols[c] = 1 - 0.5 * np.abs(pr.reindex(idx, fill_value=0) - ps.reindex(idx, fill_value=0)).sum()
    return {"overall": float(np.mean(list(cols.values()))), "per_column": {k: float(v) for k, v in cols.items()}}


def clip_to_train_range(df_syn: pd.DataFrame, df_real: pd.DataFrame, spec) -> pd.DataFrame:
    df_syn = df_syn.copy()
    for c in spec.numeric:
        df_syn[c] = df_syn[c].clip(df_real[c].min(), df_real[c].max())
    return df_syn
