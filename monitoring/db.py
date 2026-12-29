"""Работа с базой данных PostgreSQL.

Строка подключения берется из параметра или переменной окружения VKR_DB_URL,
например: postgresql://postgres:postgres@localhost:5432/vkr
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"
SNAPSHOT_COLS = ["report_date", "contract_id", "client_id", "product", "borrower_type",
                 "currency", "rate_type", "issue_date", "term_months", "amount_orig",
                 "rate_orig", "balance", "rate_current", "remaining_term", "months_on_book",
                 "is_new", "dpd", "dpd_bucket", "stage", "restructured_12m", "term_bucket",
                 "expert_segment"]


def default_url() -> str:
    return os.environ.get("VKR_DB_URL", "postgresql://postgres:postgres@localhost:5432/vkr")


def connect(url: str | None = None):
    import psycopg
    return psycopg.connect(url or default_url(), autocommit=True)


def create_schema(conn, dates) -> None:
    """Создает таблицы, секции по отчетным датам и функцию psi_sql."""
    conn.execute((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))
    for d in sorted(pd.to_datetime(pd.Series(dates)).unique()):
        d = pd.Timestamp(d)
        nxt = d + pd.Timedelta(days=1)
        name = f"portfolio_snapshot_{d:%Y_%m}"
        conn.execute(f"CREATE TABLE {name} PARTITION OF portfolio_snapshot "
                     f"FOR VALUES FROM ('{d:%Y-%m-%d}') TO ('{nxt:%Y-%m-%d}')")
    conn.execute((SQL_DIR / "psi.sql").read_text(encoding="utf-8"))


def _copy(conn, table: str, df: pd.DataFrame) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="\\N")
    buf.seek(0)
    cols = ", ".join(df.columns)
    with conn.cursor() as cur:
        with cur.copy(f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT csv, NULL '\\N')") as cp:
            while chunk := buf.read(1 << 20):
                cp.write(chunk)


def load_snapshots(conn, df: pd.DataFrame) -> int:
    """Загружает срезы командой COPY; сначала – справочник экспертных групп."""
    segs = pd.DataFrame({"segment_code": sorted(df["expert_segment"].astype(str).unique())})
    segs["description"] = "экспертная группа: продукт|заемщик|валюта|срок|просрочка"
    _copy(conn, "expert_segment", segs)
    out = df[SNAPSHOT_COLS].copy()
    for c in ["report_date", "issue_date"]:
        out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
    _copy(conn, "portfolio_snapshot", out)
    return len(out)


def read_slice(conn, date, product: str | None = None) -> pd.DataFrame:
    q = "SELECT * FROM portfolio_snapshot WHERE report_date = %s"
    params = [pd.Timestamp(date).date()]
    if product:
        q += " AND product = %s"
        params.append(product)
    with conn.cursor() as cur:
        cur.execute(q, params)
        cols = [d.name for d in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=cols)
    for c in ["amount_orig", "rate_orig", "balance", "rate_current"]:
        df[c] = df[c].astype(float)
    for c in ["report_date", "issue_date"]:
        df[c] = pd.to_datetime(df[c])
    return df


def counts_by_date(conn) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute("SELECT report_date, count(*), sum(is_new::int) FROM portfolio_snapshot "
                    "GROUP BY report_date ORDER BY report_date")
        return pd.DataFrame(cur.fetchall(), columns=["report_date", "contracts", "new_contracts"])


def save_reference(conn, product, feature, slice_type, period_from, period_to,
                   edges: np.ndarray, base_shares: np.ndarray, n_obs: int,
                   version: str = "1.0") -> int:
    e = [float(x) if np.isfinite(x) else (float("-inf") if x < 0 else float("inf")) for x in edges]
    with conn.cursor() as cur:
        cur.execute("INSERT INTO mon_reference (product, feature, slice_type, period_from, period_to, "
                    "bin_edges, base_shares, n_obs, method_version) VALUES "
                    "(%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING reference_id",
                    (product, feature, slice_type, pd.Timestamp(period_from).date(),
                     pd.Timestamp(period_to).date(), e, [float(x) for x in base_shares],
                     int(n_obs), version))
        return cur.fetchone()[0]


def psi_in_db(conn, reference_id: int, date) -> float:
    with conn.cursor() as cur:
        cur.execute("SELECT psi_sql(%s, %s)", (reference_id, pd.Timestamp(date).date()))
        return float(cur.fetchone()[0])


def save_frame(conn, table: str, df: pd.DataFrame) -> None:
    """Запись таблицы результатов (метрики, сигналы, пороги, кластеры)."""
    if len(df):
        out = df.copy()
        for c in out.columns:
            if pd.api.types.is_datetime64_any_dtype(out[c]):
                out[c] = out[c].dt.strftime("%Y-%m-%d")
            elif out[c].dtype == object and len(out) and isinstance(out[c].iloc[0], pd.Timestamp):
                out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
        _copy(conn, table, out)


def save_centers(conn, date, product: str, centers: np.ndarray, sizes, new_clusters=(),
                 version: str = "1.0") -> None:
    with conn.cursor() as cur:
        for j, c in enumerate(centers):
            cur.execute("INSERT INTO mon_cluster_center VALUES (%s,%s,%s,%s,%s,%s,%s)",
                        (pd.Timestamp(date).date(), product, j, [float(x) for x in c],
                         int(sizes[j]), j in new_clusters, version))
