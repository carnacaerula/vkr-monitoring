"""Загрузка срезов портфеля и отбор разрезов для мониторинга."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CATEGORICAL = ["product", "borrower_type", "currency", "rate_type",
               "dpd_bucket", "term_bucket", "expert_segment"]
DATE_COLS = ["report_date", "issue_date"]


def load_snapshots(path: str | Path) -> pd.DataFrame:
    """Читает срезы из CSV (в том числе .csv.gz) или Parquet и приводит типы."""
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, dtype={"dpd_bucket": str})
    for c in DATE_COLS:
        df[c] = pd.to_datetime(df[c])
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).astype("category")
    for c in ["is_new", "restructured_12m"]:
        if df[c].dtype != bool:
            df[c] = df[c].astype(str).str.lower().isin(["true", "1"])
    return df.sort_values(["report_date", "contract_id"]).reset_index(drop=True)


def report_dates(df: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(df["report_date"].unique())


def is_quarter_end(date) -> bool:
    return pd.Timestamp(date).month % 3 == 0


def date_type(date) -> str:
    """Тип отчетной даты: quarter – конец квартала, month – обычная."""
    return "quarter" if is_quarter_end(date) else "month"


def slice_at(df: pd.DataFrame, date) -> pd.DataFrame:
    """Срез портфеля на отчетную дату."""
    return df[df["report_date"] == pd.Timestamp(date)]


def new_flow(df: pd.DataFrame, date, window: int = 1) -> pd.DataFrame:
    """Поток новых выдач за `window` последних отчетных дат, включая `date`.

    Каждый договор входит в поток один раз – на дату своей выдачи, поэтому
    скользящее окно не дублирует договоры.
    """
    dates = report_dates(df)
    i = dates.index(pd.Timestamp(date))
    sel = dates[max(0, i - window + 1): i + 1]
    return df[df["report_date"].isin(sel) & df["is_new"]]


def period(df: pd.DataFrame, dates) -> pd.DataFrame:
    """Объединение срезов за несколько дат (базовый период)."""
    return df[df["report_date"].isin([pd.Timestamp(d) for d in dates])]


def load_events(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_ground_truth(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_load_log(path: str | Path) -> pd.DataFrame:
    log = pd.read_csv(path, parse_dates=["report_date"])
    return log
