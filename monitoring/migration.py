"""Матрицы миграции и винтажный анализ (параграф 2.2 ВКР)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def migration_matrix(prev: pd.Series, cur: pd.Series, normalize: bool = True) -> pd.DataFrame:
    """Матрица миграции p_ij = n_ij / n_i (формула 11).

    prev, cur – группа договора на прошлой и текущей дате, индекс – contract_id.
    Договоры, погашенные к текущей дате, попадают в столбец «выбыл».
    """
    t = pd.DataFrame({"from": prev}).join(pd.DataFrame({"to": cur.astype(object)}), how="left")
    t["to"] = t["to"].where(t["to"].notna(), "выбыл")
    m = pd.crosstab(t["from"], t["to"])
    if normalize:
        m = m.div(m.sum(axis=1), axis=0)
    return m


def diagonal_share(prev: pd.Series, cur: pd.Series) -> float:
    """Доля договоров, оставшихся в своей группе (среди не выбывших)."""
    common = prev.index.intersection(cur.index)
    if len(common) == 0:
        return float("nan")
    return float((prev.loc[common].to_numpy() == cur.loc[common].to_numpy()).mean())


def vintage_curves(df: pd.DataFrame, dpd_threshold: int = 30, max_mob: int = 24,
                   product: str | None = None, freq: str = "M", min_count: int = 30) -> pd.DataFrame:
    """Доля договоров с просрочкой свыше порога по поколениям выдачи.

    Строки – месяц выдачи (поколение), столбцы – месяцев с выдачи.
    Учитываются поколения, выданные внутри периода наблюдения; точки, где
    договоров меньше min_count, не показываются (слишком велик случайный разброс).
    """
    d = df if product is None else df[df["product"] == product]
    first = d["report_date"].min()
    d = d[d["issue_date"] >= first - pd.offsets.MonthEnd(1)]
    d = d[d["months_on_book"] <= max_mob]
    cohort = d["issue_date"].dt.to_period(freq)
    bad = (d["dpd"] > dpd_threshold).astype(float)
    g = bad.groupby([cohort, d["months_on_book"]])
    share, count = g.mean().unstack(), g.size().unstack()
    return share.where(count >= min_count)
