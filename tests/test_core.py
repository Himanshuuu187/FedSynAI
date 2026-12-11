import numpy as np, pytest, torch
from fedsynai.data import prepare, partition
from fedsynai.fl import train_federated, robust_aggregate
from fedsynai.secagg import SecureAggregator
from fedsynai import privacy as P


@pytest.fixture(scope="module")
def prep():
    return prepare("adult", 1, max_rows=6000)


def test_partition_covers_every_row_once(prep):
    for a in (None, 0.5):
        parts = partition(prep.y_train, 4, a, 0)
        assert sorted(np.concatenate(parts)) == list(range(len(prep.y_train)))


def test_non_iid_is_label_skewed(prep):
    parts = partition(prep.y_train, 4, 0.3, 0)
    rates = [prep.y_train[p].mean() for p in parts]
    assert max(rates) - min(rates) > 0.1


def test_secure_aggregation_sum_is_exact_and_masks_hide_updates():
    rng = np.random.default_rng(0)
    ups = [rng.normal(size=5000) * 0.05 for _ in range(5)]
    sa = SecureAggregator(5)
    assert np.abs(sa.sum(ups) - sum(ups)).max() < 1e-6
    masked = sa.last_masked[0].astype(np.int64).astype(float)
    assert abs(np.corrcoef(masked, ups[0])[0, 1]) < 0.05          # masked vector carries no signal


def test_dp_epsilon_monotonic():
    assert P.epsilon_dpsgd(1.5, 0.02, 500) < P.epsilon_dpsgd(1.0, 0.02, 500) < P.epsilon_dpsgd(1.0, 0.02, 1000)
    assert abs(P.epsilon_dpsgd(P.calibrate_sigma(4.0, 0.02, 600), 0.02, 600) - 4.0) < 0.1


def test_robust_aggregators_resist_outlier():
    good = [torch.ones(10) for _ in range(8)]
    bad = [torch.full((10,), 1000.0)] * 2
    assert robust_aggregate(good + bad, "fedavg", [1] * 10).mean() > 100
    assert abs(robust_aggregate(good + bad, "median").mean() - 1) < 1e-6
    assert abs(robust_aggregate(good + bad, "trimmed", trim=0.2).mean() - 1) < 1e-6


def test_federated_training_learns(prep):
    parts = partition(prep.y_train, 4, None, 0)
    _, h, info = train_federated(prep, parts, rounds=8, seed=0)
    assert h[-1]["auc"] > 0.8 and info["comm_bytes"] > 0


def test_secagg_matches_plain_training(prep):
    parts = partition(prep.y_train, 4, None, 0)
    kw = dict(rounds=3, seed=0, weighting="uniform")
    m1, _, _ = train_federated(prep, parts, **kw)
    m2, _, _ = train_federated(prep, parts, secure=True, **kw)
    from fedsynai.metrics import predict_proba
    assert np.abs(predict_proba(m1, prep.X_test) - predict_proba(m2, prep.X_test)).max() < 1e-3


def test_dpsgd_reports_requested_epsilon(prep):
    parts = partition(prep.y_train, 4, None, 0)
    _, _, info = train_federated(prep, parts, rounds=2, dp={"mode": "dpsgd", "eps": 5.0, "clip": 1.0}, seed=0)
    assert abs(info["epsilon"] - 5.0) < 0.2
