"""Модульные тесты кластеризации и сопоставления кластеров."""
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

from monitoring import clustering as cl, migration as mg


def test_match_clusters_recovers_permutation():
    prev = np.array([[0, 0], [10, 0], [0, 10]], dtype=float)
    cur = prev[[2, 0, 1]] + 0.1
    perm, dist = cl.match_clusters(prev, cur)
    assert list(perm) == [2, 0, 1]
    assert dist.max() < 0.2


def test_transfer_keeps_label_numbers():
    X, _ = make_blobs(n_samples=600, centers=4, random_state=0)
    skm = cl.StableKMeans(4, seed=0)
    r1 = skm.step(X)
    rng = np.random.default_rng(1)
    r2 = skm.step(X + rng.normal(0, 0.05, X.shape))     # почти те же данные
    assert (r1.labels == r2.labels).mean() > 0.99
    assert not r2.restarted and r2.n_iter <= r1.n_iter


def test_restart_flags_new_cluster():
    X, _ = make_blobs(n_samples=600, centers=[[0, 0], [8, 0], [0, 8]], random_state=0)
    skm = cl.StableKMeans(3, new_cluster_threshold=3.0, seed=0)
    skm.step(X)
    X2, _ = make_blobs(n_samples=600, centers=[[0, 0], [8, 0], [20, 20]], random_state=1)
    r = skm.step(X2, restart=True)
    assert r.restarted and len(r.new_clusters) == 1


def test_ari_between_dates_uses_common_contracts():
    a = pd.Series([0, 0, 1, 1], index=[1, 2, 3, 4])
    b = pd.Series([5, 5, 7, 7, 9], index=[1, 2, 3, 4, 99])
    assert cl.ari_between_dates(a, b) == 1.0


def test_suggest_k_prefers_smaller():
    t = pd.DataFrame({"k": [2, 3, 4], "silhouette": [0.300, 0.305, 0.2]})
    assert cl.suggest_k(t) == 2


def test_migration_matrix_rows_sum_to_one():
    prev = pd.Series([0, 0, 1, 1, 1], index=[1, 2, 3, 4, 5])
    cur = pd.Series([0, 1, 1, 1], index=[1, 2, 3, 4])           # договор 5 погашен
    m = mg.migration_matrix(prev, cur)
    assert np.allclose(m.sum(axis=1), 1.0)
    assert m.loc[1, "выбыл"] == 1 / 3
    assert mg.diagonal_share(prev, cur) == 0.75
