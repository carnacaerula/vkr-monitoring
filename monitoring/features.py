"""Подготовка признаков для кластеризации (таблица 8 ВКР).

Параметры масштабирования фиксируются по базовому периоду и не пересчитываются
на каждой дате: иначе сдвиг распределения частично «съедается» стандартизацией.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DPD_ORDER = {"0": 0, "1-30": 1, "31-90": 2, "90+": 3}
CONTINUOUS = ["log_amount", "rate_orig", "term_months", "months_on_book", "dpd_ord"]
CATEGORIES = ["borrower_type", "currency", "rate_type"]


def raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Исходные признаки до масштабирования."""
    out = pd.DataFrame(index=df.index)
    out["log_amount"] = np.log1p(df["amount_orig"].astype(float))            # формула (10)
    out["rate_orig"] = df["rate_orig"].astype(float)
    out["term_months"] = df["term_months"].astype(float)
    out["months_on_book"] = df["months_on_book"].astype(float)
    out["dpd_ord"] = df["dpd_bucket"].astype(str).map(DPD_ORDER).astype(float)
    out["balance_ratio"] = (df["balance"] / df["amount_orig"]).clip(0, 1.5).astype(float)
    out["is_card"] = (df["term_months"] == 0).astype(float)
    for c in CATEGORIES:
        out[c] = df[c].astype(str)
    return out


@dataclass
class Scaler:
    """Параметры стандартизации и состав категорий базового периода."""
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)
    categories: dict = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "Scaler":
        raw = raw_features(df)
        for c in CONTINUOUS:
            self.mean[c] = float(raw[c].mean())
            s = float(raw[c].std(ddof=0))
            self.std[c] = s if s > 0 else 1.0
        for c in CATEGORIES:
            vals = raw[c].value_counts()
            self.categories[c] = sorted(vals.index[vals.index.notna()])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        raw = raw_features(df)
        cols = [(raw[c] - self.mean[c]) / self.std[c] for c in CONTINUOUS]
        cols.append(raw["balance_ratio"])
        cols.append(raw["is_card"])
        for c in CATEGORIES:
            for v in self.categories[c][1:]:        # первая категория – базовая
                cols.append((raw[c] == v).astype(float))
        return np.column_stack(cols)

    def feature_names(self) -> list[str]:
        names = [f"z_{c}" for c in CONTINUOUS] + ["balance_ratio", "is_card"]
        for c in CATEGORIES:
            names += [f"{c}={v}" for v in self.categories[c][1:]]
        return names
