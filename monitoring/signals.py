"""Уровни сигналов (таблица 13 ВКР).

info     – порог предупреждения превышен в одном разрезе или по одной базе;
warning  – порог предупреждения превышен в двух разрезах или на двух датах подряд;
critical – превышен критический порог или агрегат вышел за контрольные границы.
"""
from __future__ import annotations

import pandas as pd

LEVELS = ["info", "warning", "critical"]


def classify(metrics: pd.DataFrame) -> pd.DataFrame:
    """Формирует сигналы по таблице метрик.

    Ожидаемые столбцы: report_date, product, feature, slice ('portfolio'/'new'),
    reference ('fixed'/'previous'), value, warn, crit.
    Возвращает по строке на (дату, продукт, признак) с уровнем сигнала.
    """
    m = metrics.copy()
    m["over_warn"] = m["value"] >= m["warn"]
    m["over_crit"] = m["value"] >= m["crit"]
    keys = ["product", "feature"]
    rows = []
    prev_warn: dict = {}
    for date, g in m.sort_values("report_date").groupby("report_date"):
        for key, h in g.groupby(keys, observed=True):
            n_warn = int(h["over_warn"].sum())
            crit = bool(h["over_crit"].any())
            consecutive = n_warn >= 1 and prev_warn.get(key, False)
            if crit:
                level = "critical"
            elif n_warn >= 2 or consecutive:
                level = "warning"
            elif n_warn == 1:
                level = "info"
            else:
                level = None
            prev_warn[key] = n_warn >= 1
            if level:
                top = h.sort_values("value", ascending=False).iloc[0]
                rows.append({"report_date": date, "product": key[0], "feature": key[1],
                             "level": level, "slice": top["slice"], "reference": top["reference"],
                             "value": float(top["value"])})
    return pd.DataFrame(rows, columns=["report_date", "product", "feature", "level",
                                       "slice", "reference", "value"])
