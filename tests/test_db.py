"""Интеграционные тесты с PostgreSQL. Пропускаются, если база недоступна."""
import numpy as np
import pytest

from monitoring import data as dt, metrics as mt, pipeline as pl

db = pytest.importorskip("monitoring.db")


@pytest.fixture(scope="module")
def conn(portfolio):
    try:
        c = db.connect()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"PostgreSQL недоступна: {e}")
    sample = portfolio[portfolio["report_date"].isin(dt.report_dates(portfolio)[:8])]
    db.create_schema(c, dt.report_dates(sample))
    db.load_snapshots(c, sample)
    yield c
    c.close()


def test_counts_match(conn, portfolio):
    counts = db.counts_by_date(conn)
    dates = dt.report_dates(portfolio)[:8]
    expected = portfolio[portfolio["report_date"].isin(dates)].groupby("report_date").size().to_numpy()
    assert np.array_equal(counts["contracts"].to_numpy(), expected)


def test_psi_sql_equals_python(conn, portfolio):
    dates = dt.report_dates(portfolio)
    base = dt.period(portfolio, dates[:6])
    part = base[base["product"] == "POTREB"]
    x = pl.feature_values(part, "amount_orig")
    edges = mt.quantile_edges(x)
    rid = db.save_reference(conn, "POTREB", "amount_orig", "portfolio", dates[0], dates[5],
                            edges, mt.shares(x, edges), len(x))
    cur = dt.slice_at(portfolio[portfolio["product"] == "POTREB"], dates[7])
    assert abs(db.psi_in_db(conn, rid, dates[7]) - mt.psi(x, pl.feature_values(cur, "amount_orig"), edges)) < 1e-9


def test_read_slice_roundtrip(conn, portfolio):
    d = dt.report_dates(portfolio)[3]
    s = db.read_slice(conn, d, "MSB")
    ref = dt.slice_at(portfolio[portfolio["product"] == "MSB"], d)
    assert len(s) == len(ref)
    assert abs(s["balance"].sum() - ref["balance"].sum()) < 1e-3
