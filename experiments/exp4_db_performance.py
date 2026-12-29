"""Эксперимент 4. Работа с PostgreSQL и производительность.

1) Загрузка срезов в секционированную таблицу, сверка числа записей.
2) Сверка PSI, рассчитанного в базе функцией psi_sql, с расчетом на Python.
3) Полный цикл на отчетную дату: чтение среза из базы, метрики, сигналы,
   кластеризация, запись результатов. Время на дату – для демонстрационного
   (≈12,5 тыс. договоров) и полного (≈38 тыс.) масштаба; требование НФТ-3.

Нужна запущенная PostgreSQL (см. docker-compose.yml) и переменная VKR_DB_URL.

Результаты: exp4_db_check.csv, exp4_performance.csv, exp4_signals.csv.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from common import generate, load_main, save_table
from monitoring import clustering as cl, data as dt, db, features as fe, metrics as mt
from monitoring import pipeline as pl, signals as sg


def full_cycle(conn, df, dates, base, scale_label, k=3):
    """Регламентный расчет по всем датам после базы; время на каждую дату."""
    cfg = pl.DriftConfig(base_dates=base, new_window=3)
    mon = pl.DriftMonitor(df, cfg)
    mon.calibrate(dates[:12])
    scalers = {p: fe.Scaler().fit(dt.period(df[df["product"] == p], base)) for p in pl.PRODUCTS}
    models = {p: cl.StableKMeans(k) for p in pl.PRODUCTS}
    times, metrics_all = [], []
    for d in dates[len(base):]:
        t0 = time.perf_counter()
        _ = db.read_slice(conn, d)                       # чтение среза из базы
        m = mon.evaluate(d)
        metrics_all.append(m)
        for p in pl.PRODUCTS:
            s = dt.slice_at(df[df["product"] == p], d)
            r = models[p].step(scalers[p].transform(s))
            if scale_label == "демонстрационный":
                db.save_centers(conn, d, p, r.centers, np.bincount(r.labels, minlength=k), r.new_clusters)
                mem = pd.DataFrame({"report_date": d, "product": p, "contract_id": s["contract_id"].to_numpy(),
                                    "cluster_id": r.labels, "distance": np.nan})
                db.save_frame(conn, "mon_cluster_member", mem)
        if scale_label == "демонстрационный":
            out = m.rename(columns={"slice": "slice_type", "reference": "reference_type"})
            db.save_frame(conn, "mon_metric", out[["report_date", "date_type", "product", "feature",
                                                   "slice_type", "reference_type", "metric", "value", "n_obs"]])
        times.append({"scale": scale_label, "report_date": d.date(), "contracts": int((df["report_date"] == d).sum()),
                      "seconds": time.perf_counter() - t0})
    return pd.DataFrame(times), pd.concat(metrics_all, ignore_index=True)


def main():
    conn = db.connect()
    df = load_main()
    dates = dt.report_dates(df)
    base = dates[:6]
    checks = []

    t0 = time.perf_counter()
    db.create_schema(conn, dates)
    n = db.load_snapshots(conn, df)
    load_sec = time.perf_counter() - t0
    counts = db.counts_by_date(conn)
    checks.append({"check": "загрузка срезов", "python": len(df), "database": int(counts["contracts"].sum()),
                   "match": len(df) == int(counts["contracts"].sum()), "seconds": load_sec})

    # Сверка PSI: Python и SQL
    bp = dt.period(df, base)
    diffs = []
    for p, f, s in [("POTREB", "amount_orig", "portfolio"), ("POTREB", "rate_orig", "new"),
                    ("MSB", "rate_orig", "portfolio"), ("AUTO", "term_months", "new")]:
        part = bp[bp["product"] == p]
        part = part if s == "portfolio" else part[part["is_new"]]
        x = pl.feature_values(part, f)
        edges = mt.quantile_edges(x)
        rid = db.save_reference(conn, p, f, s, base[0], base[-1], edges, mt.shares(x, edges), len(x))
        for d in [dates[10], dates[18], dates[30]]:
            cur = dt.slice_at(df[df["product"] == p], d)
            cur = cur if s == "portfolio" else cur[cur["is_new"]]
            v_py = mt.psi(x, pl.feature_values(cur, f), edges)
            v_db = db.psi_in_db(conn, rid, d)
            diffs.append(abs(v_py - v_db))
    checks.append({"check": "PSI: Python и функция psi_sql", "python": len(diffs), "database": len(diffs),
                   "match": max(diffs) < 1e-3, "seconds": np.nan, "max_abs_diff": max(diffs)})

    # Полный цикл, демонстрационный масштаб (с записью результатов в базу)
    perf, metrics = full_cycle(conn, df, dates, base, "демонстрационный")
    sig = sg.classify(metrics[metrics["metric"] == "psi"])
    db.save_frame(conn, "mon_signal", sig.rename(columns={"slice": "slice_type", "reference": "reference_type"}))
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM mon_metric"); n_metric = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM mon_cluster_member"); n_member = cur.fetchone()[0]
    checks.append({"check": "запись метрик и кластеров", "python": len(metrics), "database": n_metric,
                   "match": len(metrics) == n_metric, "seconds": np.nan, "cluster_members": n_member})
    save_table(sig.groupby(["level"]).size().reset_index(name="signals"), "exp4_signals")
    save_table(sig, "exp4_signal_journal")

    # Полный масштаб: только время (данные не записываются, чтобы не дублировать таблицы)
    full = generate("full_scale", issuance=1200)
    fdates = dt.report_dates(full)
    conn.execute("TRUNCATE portfolio_snapshot, expert_segment CASCADE")
    db.load_snapshots(conn, full)
    perf_full, _ = full_cycle(conn, full, fdates[:18], fdates[:6], "полный")
    perf_all = pd.concat([perf, perf_full], ignore_index=True)
    save_table(perf_all, "exp4_performance_by_date")
    summary = perf_all.groupby("scale").agg(dates=("seconds", "size"), contracts_mean=("contracts", "mean"),
                                            seconds_mean=("seconds", "mean"), seconds_max=("seconds", "max")).reset_index()
    save_table(summary, "exp4_performance")
    save_table(pd.DataFrame(checks), "exp4_db_check")
    print(pd.DataFrame(checks).to_string()); print(summary.to_string())
    print(sig.groupby("level").size())


if __name__ == "__main__":
    main()
