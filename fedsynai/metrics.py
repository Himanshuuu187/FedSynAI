import numpy as np, torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, balanced_accuracy_score


@torch.no_grad()
def predict_proba(model, X) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(torch.as_tensor(X))).numpy()


def scores(y, p, thr=0.5) -> dict:
    pred = (p >= thr).astype(int)
    return {"accuracy": float(accuracy_score(y, pred)), "f1": float(f1_score(y, pred)),
            "auc": float(roc_auc_score(y, p)), "bal_acc": float(balanced_accuracy_score(y, pred))}


def evaluate(model, X, y) -> dict:
    return scores(y, predict_proba(model, X))


def fairness(y, p, group_priv: np.ndarray, thr=0.5) -> dict:
    """Group fairness between privileged / unprivileged group: demographic-parity and equal-opportunity gaps."""
    pred = (p >= thr).astype(int)
    out = {}
    for name, m in (("priv", group_priv), ("unpriv", ~group_priv)):
        out[f"sel_{name}"] = float(pred[m].mean())
        pos = m & (y == 1)
        out[f"tpr_{name}"] = float(pred[pos].mean()) if pos.any() else float("nan")
    out["dp_gap"] = abs(out["sel_priv"] - out["sel_unpriv"])
    out["eo_gap"] = abs(out["tpr_priv"] - out["tpr_unpriv"])
    return out
