"""Кластеризация срезов с переносом центров (параграф 2.2 ВКР).

Шаги на отчетную дату t:
  1) признаки готовятся с параметрами масштабирования базового периода;
  2) k-means запускается из центров даты t−1 (одна инициализация);
     если центров нет или сработал сигнал дрейфа – k-means++ с n_init запусками;
  3) итерации до сходимости;
  4) кластеры дат t и t−1 сопоставляются венгерским алгоритмом,
     min Σ ||μ_k(t) − μ_π(k)(t−1)|| – формула (9);
  5) рассчитываются ARI с предыдущей датой и силуэт на выборке;
  6) центры и принадлежность сохраняются.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.tree import DecisionTreeClassifier, export_text


def silhouette(X: np.ndarray, labels: np.ndarray, sample: int = 3000, seed: int = 0) -> float:
    """Средний силуэт (формула 8) на случайной выборке: полный расчет – O(n²)."""
    if len(np.unique(labels)) < 2:
        return float("nan")
    n = min(sample, len(X))
    return float(silhouette_score(X, labels, sample_size=n, random_state=seed))


def choose_k(X: np.ndarray, k_range=range(2, 13), sample: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Данные для выбора k: инерция (метод «локтя») и средний силуэт."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    Xs = X[idx]
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit(Xs)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Xs, km.labels_)})
    return pd.DataFrame(rows)


def ward_linkage(X: np.ndarray, sample: int = 2000, seed: int = 0) -> np.ndarray:
    """Матрица связей метода Уорда на выборке – для дендрограммы."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    return linkage(X[idx], method="ward")


def suggest_k(table: pd.DataFrame, max_k: int = 12) -> int:
    """k с наибольшим силуэтом; при близких значениях (в пределах 0,01) – меньший k."""
    t = table[table["k"] <= max_k]
    best = t["silhouette"].max()
    return int(t[t["silhouette"] >= best - 0.01]["k"].min())


def match_clusters(prev_centers: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Сопоставление кластеров двух дат – задача о назначениях.

    Возвращает perm, где perm[j] – номер кластера прошлой даты, сопоставленный
    кластеру j текущей даты, и расстояния между сопоставленными центрами.
    """
    cost = np.linalg.norm(centers[:, None, :] - prev_centers[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    perm = np.empty(len(centers), dtype=int)
    perm[rows] = cols
    return perm, cost[rows, cols]


@dataclass
class StepResult:
    labels: np.ndarray
    centers: np.ndarray
    n_iter: int
    restarted: bool
    new_clusters: list
    match_distance: np.ndarray


class StableKMeans:
    """k-means с переносом центров с предыдущей даты и сопоставлением кластеров."""

    def __init__(self, k: int, n_init: int = 10, new_cluster_threshold: float = 1.0, seed: int = 0):
        self.k = k
        self.n_init = n_init
        self.threshold = new_cluster_threshold
        self.seed = seed
        self.centers: np.ndarray | None = None

    def step(self, X: np.ndarray, restart: bool = False) -> StepResult:
        if self.centers is None or restart:
            km = KMeans(n_clusters=self.k, init="k-means++", n_init=self.n_init,
                        random_state=self.seed).fit(X)
            labels, centers = km.labels_, km.cluster_centers_
            new, dist = [], np.zeros(self.k)
            if self.centers is not None:              # пересчет после сигнала дрейфа
                perm, dist = match_clusters(self.centers, centers)
                labels, centers = perm[labels], centers[np.argsort(perm)]
                dist = dist[np.argsort(perm)]
                new = [int(j) for j in range(self.k) if dist[j] > self.threshold]
            self.centers = centers
            return StepResult(labels, centers, km.n_iter_, True, new, dist)
        km = KMeans(n_clusters=self.k, init=self.centers, n_init=1).fit(X)
        perm, dist = match_clusters(self.centers, km.cluster_centers_)
        labels = perm[km.labels_]
        order = np.argsort(perm)
        centers = km.cluster_centers_[order]
        dist = dist[order]
        new = [int(j) for j in range(self.k) if dist[j] > self.threshold]
        self.centers = centers
        return StepResult(labels, centers, km.n_iter_, False, new, dist)


def restart_kmeans(X: np.ndarray, k: int, seed: int, n_init: int = 10) -> tuple[np.ndarray, np.ndarray, int]:
    """Базовый вариант для сравнения: пересчет с нуля на каждую дату."""
    km = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed).fit(X)
    return km.labels_, km.cluster_centers_, km.n_iter_


def ari_between_dates(prev: pd.Series, cur: pd.Series) -> float:
    """ARI между разбиениями двух дат на общих договорах (индекс – contract_id)."""
    common = prev.index.intersection(cur.index)
    if len(common) < 2:
        return float("nan")
    return float(adjusted_rand_score(prev.loc[common], cur.loc[common]))


def describe_clusters(raw: pd.DataFrame, labels: np.ndarray, max_depth: int = 3,
                      seed: int = 0) -> tuple[float, str]:
    """Описание кластеров неглубоким деревом решений по исходным признакам.

    Возвращает долю верно предсказанных кластеров и текст правил.
    """
    X = raw.select_dtypes("number")
    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=seed).fit(X, labels)
    acc = float((tree.predict(X) == labels).mean())
    return acc, export_text(tree, feature_names=list(X.columns), decimals=1)


def cluster_profile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Профиль кластеров в исходных единицах: размер и медианы ключевых признаков."""
    t = df.assign(cluster=labels)
    prof = t.groupby("cluster").agg(
        n=("contract_id", "size"),
        amount_median=("amount_orig", "median"),
        rate_median=("rate_orig", "median"),
        term_median=("term_months", "median"),
        mob_median=("months_on_book", "median"),
        dpd30_share=("dpd", lambda x: (x > 30).mean()),
    )
    prof["share"] = prof["n"] / prof["n"].sum()
    return prof
