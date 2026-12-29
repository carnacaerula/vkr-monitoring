"""Меры изменений распределений (параграф 2.1 ВКР).

PSI = Σ (q_i − p_i) · ln(q_i / p_i)                         – формула (3)
E[PSI_0] ≈ (B − 1) · (1/n_баз + 1/n_тек)                    – формула (4)
D = max |F_баз(x) − F_тек(x)|                               – формула (5)
Контрольные границы: среднее ± 3σ по базовому периоду        – формула (6)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-4          # замена нулевых долей
PSI_WARN = 0.10     # общепринятые пороги PSI
PSI_CRIT = 0.25


def quantile_edges(base: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Границы интервалов по квантилям базового распределения.

    Совпадающие границы (например, у срока, кратного году) объединяются,
    поэтому интервалов может быть меньше n_bins. Крайние границы – ±∞,
    чтобы любое новое значение попало в какой-то интервал.
    """
    base = np.asarray(base, dtype=float)
    base = base[~np.isnan(base)]
    q = np.quantile(base, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(q)
    edges[0], edges[-1] = -np.inf, np.inf
    if len(edges) < 3:  # почти константный признак: два интервала по значению
        v = edges[1] if len(edges) > 1 else 0.0
        edges = np.array([-np.inf, v, np.inf])
    return edges


def shares(values: np.ndarray, edges: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Доли наблюдений по интервалам; пропуски – отдельный последний интервал."""
    values = np.asarray(values, dtype=float)
    nan = np.isnan(values)
    counts = np.histogram(values[~nan], bins=edges)[0].astype(float)
    counts = np.append(counts, nan.sum())
    total = counts.sum()
    p = counts / total if total else np.full_like(counts, 1 / len(counts))
    p = np.where(p == 0, eps, p)
    return p / p.sum()


def psi_from_shares(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum((q - p) * np.log(q / p)))


def psi(base, current, edges: np.ndarray | None = None, n_bins: int = 10) -> float:
    """PSI непрерывного признака; границы берутся из базы, если не заданы."""
    if edges is None:
        edges = quantile_edges(base, n_bins)
    return psi_from_shares(shares(base, edges), shares(current, edges))


def psi_categorical(base, current, min_share: float = 0.01) -> float:
    """PSI категориального признака: категория – интервал, редкие – в «прочие»."""
    b = pd.Series(base).astype(str)
    c = pd.Series(current).astype(str)
    freq = b.value_counts(normalize=True)
    keep = set(freq[freq >= min_share].index)
    b = b.where(b.isin(keep), "__other__")
    c = c.where(c.isin(keep), "__other__")
    cats = sorted(set(b) | set(c))
    p = b.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    q = c.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    p = np.where(p == 0, EPS, p); q = np.where(q == 0, EPS, q)
    return psi_from_shares(p / p.sum(), q / q.sum())


def psi_noise(n_bins: int, n_base: int, n_cur: int) -> float:
    """Ожидаемый PSI при отсутствии изменений, формула (4)."""
    return (n_bins - 1) * (1.0 / n_base + 1.0 / n_cur)


def ks_stat(base, current) -> float:
    """Статистика D двухвыборочного критерия Колмогорова–Смирнова.

    На больших срезах p-значение почти всегда мало, поэтому используется
    сама статистика как мера величины расхождения.
    """
    b = np.asarray(base, dtype=float); c = np.asarray(current, dtype=float)
    b = b[~np.isnan(b)]; c = c[~np.isnan(c)]
    return float(stats.ks_2samp(b, c, method="asymp").statistic)


def calibrate_thresholds(values, q_warn: float = 0.95, q_crit: float = 0.99,
                         floor_warn: float = PSI_WARN, floor_crit: float = PSI_CRIT) -> tuple[float, float]:
    """Калибровка порогов по квантилям метрики в спокойный период.

    Если калиброванный порог ниже общепринятого, используется общепринятый.
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return floor_warn, floor_crit
    return max(float(np.quantile(v, q_warn)), floor_warn), max(float(np.quantile(v, q_crit)), floor_crit)


def control_limits(history, k: float = 3.0) -> tuple[float, float, float]:
    """Центральная линия и границы контрольной карты Шухарта: среднее ± kσ."""
    h = np.asarray(history, dtype=float)
    m, s = float(np.mean(h)), float(np.std(h, ddof=1)) if len(h) > 1 else 0.0
    return m, m - k * s, m + k * s


def robust_sigma(x) -> float:
    """Оценка σ по медиане скользящих размахов: σ = med|x_t − x_(t−1)| / 0,954.

    Так оценивают разброс в карте индивидуальных значений; медиана вместо
    среднего размаха делает оценку устойчивой к единичному сбою в базе.
    """
    x = np.asarray(x, dtype=float)
    return float(np.median(np.abs(np.diff(x))) / 0.954)


def control_chart(values: pd.Series, date_types: pd.Series, base_mask: pd.Series,
                  by_type: bool = True, k: float = 3.0, robust: bool = True) -> pd.DataFrame:
    """Контрольная карта ряда агрегатов.

    by_type=True – центральная линия считается отдельно для обычных и
    квартальных дат (решение ADR-3), а разброс – по отклонениям от своего
    центра, объединенным для обоих типов: квартальных дат в истории мало,
    и отдельная оценка их разброса неустойчива.
    by_type=False – общие центр и границы, как в классической карте.
    robust=True – центр по медиане, σ по медиане скользящих размахов,
    чтобы сбой внутри базового периода не расширял границы.
    """
    out = pd.DataFrame({"value": values, "date_type": date_types})
    base = out[base_mask]
    center_fn = np.median if robust else np.mean
    if by_type:
        centers = base.groupby("date_type")["value"].agg(center_fn).to_dict()
        resid = base["value"] - base["date_type"].map(centers)
    else:
        c = float(center_fn(base["value"]))
        centers = {t: c for t in out["date_type"].unique()}
        resid = base["value"] - c
    sigma = robust_sigma(resid) if robust else float(np.std(resid, ddof=1))
    out["center"] = out["date_type"].map(centers)
    out["lcl"] = out["center"] - k * sigma
    out["ucl"] = out["center"] + k * sigma
    out["out_of_control"] = (out["value"] > out["ucl"]) | (out["value"] < out["lcl"])
    return out
