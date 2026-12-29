"""Запуск мониторинга из командной строки.

Примеры:
    python -m monitoring --data data/portfolio_snapshots.csv.gz --out results/run
    python -m monitoring --data data/portfolio_snapshots.csv.gz --out results/run --db postgresql://postgres:postgres@localhost:5432/vkr

Что делает:
    1) читает срезы портфеля;
    2) калибрует пороги PSI на спокойном периоде (первые --calm дат);
    3) на каждую дату после базового периода считает PSI и статистику D
       в двух разрезах (портфель и поток новых выдач) и по двум базам;
    4) формирует сигналы трех уровней;
    5) кластеризует каждый продукт с переносом центров и сопоставлением кластеров;
    6) сохраняет таблицы и графики в --out, при указании --db – и в PostgreSQL.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import clustering as cl, data as dt, features as fe, migration as mg, pipeline as pl, signals as sg


def main(argv=None):
    ap = argparse.ArgumentParser(description="Мониторинг бесконечных данных кредитного портфеля")
    ap.add_argument("--data", required=True, help="срезы: .csv, .csv.gz или .parquet")
    ap.add_argument("--out", default="results/run", help="папка для результатов")
    ap.add_argument("--base", type=int, default=6, help="число дат базового периода")
    ap.add_argument("--calm", type=int, default=12, help="число дат спокойного периода для калибровки")
    ap.add_argument("--window", type=int, default=3, help="окно потока новых выдач, дат")
    ap.add_argument("--k", type=int, default=0, help="число кластеров (0 – подобрать по силуэту)")
    ap.add_argument("--db", default=None, help="строка подключения PostgreSQL (необязательно)")
    a = ap.parse_args(argv)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    df = dt.load_snapshots(a.data)
    dates = dt.report_dates(df)
    base = dates[:a.base]
    print(f"Срезов: {len(dates)}, строк: {len(df):,}, договоров: {df['contract_id'].nunique():,}")

    # Оценка изменений
    mon = pl.DriftMonitor(df, pl.DriftConfig(base_dates=base, new_window=a.window))
    thr = mon.calibrate(dates[:a.calm])
    metrics = mon.run()
    signals = sg.classify(metrics[metrics["metric"] == "psi"])
    thr.to_csv(out / "thresholds.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    signals.to_csv(out / "signals.csv", index=False, encoding="utf-8-sig")
    print(f"Метрик: {len(metrics):,}; сигналов: {len(signals)} "
          f"({', '.join(f'{k}: {v}' for k, v in signals['level'].value_counts().items())})")

    # Кластеризация с переносом центров; пересчет – на датах критических сигналов по новым выдачам
    rows, members = [], []
    for p in pl.PRODUCTS:
        d = df[df["product"] == p]
        scaler = fe.Scaler().fit(dt.period(d, base))
        k = a.k or cl.suggest_k(cl.choose_k(scaler.transform(dt.slice_at(d, base[-1]))))
        crit = signals[(signals["product"] == p) & (signals["slice"] == "new") & (signals["level"] == "critical")]
        restarts = []
        for date in sorted(crit["report_date"].unique()):     # первая дата каждой серии сигналов
            i = dates.index(pd.Timestamp(date))
            if i == 0 or dates[i - 1] not in set(crit["report_date"]):
                restarts.append(pd.Timestamp(date))
        run = pl.run_clustering(df, p, k, base, mode="transfer", restart_dates=restarts)
        ds = sorted(run.labels)
        run.table["label_consistency"] = [np.nan] + [mg.diagonal_share(run.labels[x], run.labels[y])
                                                     for x, y in zip(ds[:-1], ds[1:])]
        rows.append(run.table.assign(product=p, k=k))
        for date, lab in run.labels.items():
            members.append(pd.DataFrame({"report_date": date, "product": p,
                                         "contract_id": lab.index, "cluster_id": lab.to_numpy()}))
    clusters = pd.concat(rows, ignore_index=True)
    clusters.to_csv(out / "clusters_by_date.csv", index=False, encoding="utf-8-sig")
    membership = pd.concat(members, ignore_index=True)
    membership.to_parquet(out / "cluster_membership.parquet", index=False)
    print("Кластеризация: средний ARI между датами "
          f"{clusters['ari_prev'].mean():.3f}, доля договоров с тем же номером кластера "
          f"{clusters['label_consistency'].mean():.3f}")

    # Отчет: PSI по продуктам
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    psi = metrics[(metrics["metric"] == "psi") & (metrics["reference"] == "fixed")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, s in zip(axes, ["portfolio", "new"]):
        g = psi[psi["slice"] == s].groupby(["report_date", "product"], observed=True)["value"].max().unstack()
        g.plot(ax=ax, lw=1.5)
        ax.axhline(0.1, color="k", ls="--", lw=0.8); ax.set_yscale("log")
        ax.set_title("Портфель" if s == "portfolio" else f"Новые выдачи (окно {a.window} мес.)")
        ax.set_ylabel("Максимальный PSI по признакам"); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(out / "psi_overview.png", dpi=150); plt.close(fig)

    if a.db:
        from . import db
        conn = db.connect(a.db)
        db.create_schema(conn, dates)
        db.load_snapshots(conn, df)
        db.save_frame(conn, "mon_metric", metrics.rename(columns={"slice": "slice_type", "reference": "reference_type"})[
            ["report_date", "date_type", "product", "feature", "slice_type", "reference_type", "metric", "value", "n_obs"]])
        db.save_frame(conn, "mon_signal", signals.rename(columns={"slice": "slice_type", "reference": "reference_type"}))
        db.save_frame(conn, "mon_cluster_member", membership.assign(distance=np.nan))
        print("Результаты записаны в PostgreSQL")
    print(f"Готово за {time.perf_counter() - t0:.0f} с. Результаты: {out.resolve()}")


if __name__ == "__main__":
    main()
