"""Модульные тесты мер изменений: известные ответы и эталон SciPy."""
import numpy as np
import pandas as pd
from scipy import stats

from monitoring import metrics as mt


def test_psi_identical_is_zero():
    x = np.random.default_rng(0).normal(size=5000)
    assert mt.psi(x, x) < 1e-12


def test_psi_manual_value():
    # две корзины: 50/50 против 40/60 → (0,4−0,5)·ln(0,8) + (0,6−0,5)·ln(1,2)
    p = np.array([0.5, 0.5]); q = np.array([0.4, 0.6])
    expected = (0.4 - 0.5) * np.log(0.8) + (0.6 - 0.5) * np.log(1.2)
    assert abs(mt.psi_from_shares(p, q) - expected) < 1e-12


def test_psi_grows_with_shift():
    rng = np.random.default_rng(1)
    base = rng.normal(size=20000)
    values = [mt.psi(base, rng.normal(loc=d, size=20000)) for d in (0.0, 0.25, 0.5, 1.0)]
    assert values == sorted(values)
    assert values[0] < 0.01 and values[-1] > 0.25


def test_psi_noise_matches_simulation():
    """Формула (4) согласуется со средним PSI при отсутствии изменений."""
    rng = np.random.default_rng(2)
    base = rng.normal(size=2000)
    edges = mt.quantile_edges(base)
    sims = [mt.psi(base, rng.normal(size=300), edges) for _ in range(300)]
    expected = mt.psi_noise(10, 2000, 300)
    assert abs(np.mean(sims) - expected) / expected < 0.25


def test_edges_merge_ties():
    term = np.repeat([12, 24, 36, 48, 60], 200)
    edges = mt.quantile_edges(term)
    assert len(edges) - 1 < 10 and np.isinf(edges[0]) and np.isinf(edges[-1])


def test_missing_values_bin():
    base = np.r_[np.arange(100.0), [np.nan] * 0]
    cur = np.r_[np.arange(100.0), [np.nan] * 50]
    assert mt.psi(base, cur) > 0.1        # рост доли пропусков – сам по себе сигнал


def test_psi_categorical():
    b = ["RUB"] * 90 + ["CNY"] * 9 + ["USD"] * 1
    assert mt.psi_categorical(b, b) < 1e-12
    assert mt.psi_categorical(b, ["RUB"] * 60 + ["CNY"] * 40) > 0.1


def test_ks_matches_scipy():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=1000), rng.normal(0.3, size=800)
    assert abs(mt.ks_stat(a, b) - stats.ks_2samp(a, b).statistic) < 1e-12


def test_calibrate_uses_floor():
    warn, crit = mt.calibrate_thresholds([0.01, 0.02, 0.03])
    assert (warn, crit) == (mt.PSI_WARN, mt.PSI_CRIT)
    warn, crit = mt.calibrate_thresholds(np.linspace(0, 0.5, 101))
    assert abs(warn - 0.475) < 1e-9 and crit > warn


def test_control_chart_by_type():
    """Квартальный скачок не дает сигнала при границах по типу даты, сбой – дает."""
    dates = pd.date_range("2024-01-31", periods=24, freq="ME")
    types = pd.Series(["quarter" if d.month % 3 == 0 else "month" for d in dates])
    rng = np.random.default_rng(4)
    v = pd.Series(np.where(types == "quarter", 6000, 4200) + rng.normal(0, 60, 24))
    v.iloc[19] = 2300                       # сбой выгрузки (обычная дата)
    base = pd.Series(np.arange(24) < 12)
    ch = mt.control_chart(v, types, base, by_type=True)
    assert ch["out_of_control"].iloc[19]
    assert not ch.loc[types == "quarter", "out_of_control"].any()
