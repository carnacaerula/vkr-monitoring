"""Сценарные тесты на синтетическом портфеле с заложенными событиями."""
import pandas as pd

from monitoring import data as dt, pipeline as pl


def test_dataset_shape(portfolio):
    dates = dt.report_dates(portfolio)
    assert len(dates) == 36 and len(portfolio) > 400_000
    assert portfolio.groupby("report_date")["contract_id"].apply(lambda s: s.is_unique).all()


def test_new_flow_window_has_no_duplicates(portfolio):
    d = dt.report_dates(portfolio)[10]
    flow = dt.new_flow(portfolio, d, window=3)
    assert flow["contract_id"].is_unique
    assert flow["report_date"].nunique() == 3


def test_e2_detected_in_new_flow_before_portfolio(portfolio):
    """Гипотеза Г1 на событии E2: сигнал по новым выдачам раньше, чем по портфелю."""
    dates = dt.report_dates(portfolio)
    cfg = pl.DriftConfig(base_dates=dates[:6], products=["POTREB"], features=["amount_orig"], new_window=3)
    m = pl.DriftMonitor(portfolio, cfg).run(dates[6:])
    start = pd.Timestamp("2025-07-31")
    new = pl.first_alarm(m, "POTREB", "amount_orig", "new", start)
    portf = pl.first_alarm(m, "POTREB", "amount_orig", "portfolio", start)
    assert new is not None and new <= start + pd.offsets.MonthEnd(3)
    assert portf is None or portf > new


def test_no_alarms_in_portfolio_during_calm_period(portfolio):
    dates = dt.report_dates(portfolio)
    cfg = pl.DriftConfig(base_dates=dates[:6], products=["POTREB", "AUTO"])
    m = pl.DriftMonitor(portfolio, cfg).run(dates[6:12])
    psi = m[(m["metric"] == "psi") & (m["slice"] == "portfolio")]
    assert (psi["value"] < psi["warn"]).all()
