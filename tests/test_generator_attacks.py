import numpy as np, torch
from fedsynai.data import prepare, partition
from fedsynai.fedgen import train_federated_generator
from fedsynai.attacks import analytic_inversion, _grad_vec, dcr_mia
from fedsynai.model import MLP


def test_federated_generator_samples_in_feature_space():
    p = prepare("diabetes", 0)
    g, _ = train_federated_generator(p, partition(p.y_train, 4, None, 0), rounds=3)
    X, y = g.sample(200, 0.3)
    assert X.shape == (200, p.n_features) and abs(y.mean() - 0.3) < 0.02
    df = g.to_dataframe(X, y)
    assert list(df.columns)[:-1] == p.spec.numeric + p.spec.categorical


def test_gradient_inversion_exact_for_single_record():
    p = prepare("diabetes", 0)
    m = MLP(p.n_features)
    x, y = torch.as_tensor(p.X_train[:1]), torch.as_tensor(p.y_train[:1])
    xr = analytic_inversion(m, _grad_vec(m, x, y), p.n_features)
    assert torch.allclose(xr, x[0], atol=1e-4)


def test_dcr_mia_near_chance_for_independent_synthetic():
    rng = np.random.default_rng(0)
    A, B, S = (rng.normal(size=(500, 8)) for _ in range(3))
    assert abs(dcr_mia(S, A, B, n=400)["auc"] - 0.5) < 0.1
