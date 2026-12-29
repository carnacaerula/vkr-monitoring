"""Эксперимент 1. Проверка гипотезы Г1: изменение условий выдачи раньше видно
в потоке новых выдач, чем в портфеле.

Результаты:
  exp1_detection.csv      – даты первых сигналов по событиям, признакам и разрезам;
  exp1_false_alarms.csv   – ложные сигналы в спокойный период при разных настройках;
  exp1_thresholds.csv     – калиброванные пороги;
  exp1_sensitivity.csv    – задержка обнаружения при разной силе события E2;
  exp1_psi_potreb.png     – PSI портфеля и потока новых выдач во времени;
  exp1_noise.png          – фоновый PSI потока новых выдач и формула (4);
  exp1_vintage.png        – винтажные кривые потребкредитов.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (EVENTS, comma, generate, load_main, mark_events, plt, save, save_table)
from monitoring import data as dt, metrics as mt, migration as mg, pipeline as pl

# Какие признаки должно затронуть каждое событие
EVENT_FEATURES = {
    "E1": [("POTREB", "rate_orig"), ("AUTO", "rate_orig"), ("IPOTEKA", "rate_orig"),
           ("MSB", "rate_orig"), ("CARD", "rate_orig")],
    "E2": [("POTREB", "amount_orig"), ("POTREB", "term_months")],
    "E3": [("POTREB", "amount_orig"), ("POTREB", "rate_orig"), ("POTREB", "term_months")],
}


def months_between(a, b):
    if a is None or b is None:
        return np.nan
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    return (b.year - a.year) * 12 + b.month - a.month


SETTINGS = [("окно 1 мес., пороги 0,1/0,25", 1, False),
            ("окно 3 мес., пороги 0,1/0,25", 3, False),
            ("окно 3 мес., калиброванные пороги", 3, True)]


def detection_table(df, dates, calibrated):
    """Даты первых сигналов. Для E3 база сравнения переустанавливается на период
    после E2: аналитик, разобрав сигнал E2, принимает новый режим выдачи за норму."""
    rows = []
    phases = {"E1": dates[:6], "E2": dates[:6], "E3": dates[19:24]}
    cache = {}
    for ev, feats in EVENT_FEATURES.items():
        base = tuple(phases[ev])
        for label, w, cal in SETTINGS:
            key = (base, w, cal)
            if key not in cache:
                cfg = pl.DriftConfig(base_dates=list(base), new_window=w,
                                     thresholds=dict(calibrated) if cal else {})
                cache[key] = pl.DriftMonitor(df, cfg).run([d for d in dates if d > base[-1]])
            m = cache[key]
            for p, f in feats:
                start = pd.Timestamp(EVENTS[ev])
                portf = pl.first_alarm(m, p, f, "portfolio", start)
                new = pl.first_alarm(m, p, f, "new", start)
                rows.append({"event": ev, "product": p, "feature": f, "setting": label,
                             "event_date": start.date(),
                             "first_alarm_new": new.date() if new is not None else None,
                             "first_alarm_portfolio": portf.date() if portf is not None else None,
                             "lag_new_months": months_between(start, new),
                             "lag_portfolio_months": months_between(start, portf)})
    return pd.DataFrame(rows)


def false_alarms(df_eval, calm, thresholds=None, window=1, auto=False, label=""):
    """Доля значений PSI выше порога предупреждения в спокойный период."""
    cfg = pl.DriftConfig(base_dates=calm[:6], new_window=window, auto_window=auto,
                         thresholds=dict(thresholds or {}))
    m = pl.DriftMonitor(df_eval, cfg).run(calm[6:])
    m = m[(m["metric"] == "psi") & (m["reference"] == "fixed")]
    out = []
    for s, g in m.groupby("slice"):
        out.append({"setting": label, "slice": s, "values": len(g),
                    "false_alarms": int((g["value"] >= g["warn"]).sum()),
                    "share": float((g["value"] >= g["warn"]).mean()),
                    "psi_median": float(g["value"].median()), "psi_max": float(g["value"].max())})
    return out


def main():
    df = load_main()
    dates = dt.report_dates(df)
    calm = dates[:12]                       # до начала E1

    # 1. Калибровка порогов на спокойном периоде основных данных (окно 3 мес. –
    #    по правилу минимального объема, так как месячный поток каждого продукта меньше 500)
    cal_mon = pl.DriftMonitor(df, pl.DriftConfig(base_dates=calm[:6], new_window=3))
    thr = cal_mon.calibrate(calm)
    save_table(thr, "exp1_thresholds")
    calibrated = cal_mon.cfg.thresholds
    flows = df[df["is_new"] & df["report_date"].isin(calm)].groupby(["product", "report_date"],
                                                                     observed=True).size()
    save_table(flows.groupby("product", observed=True).agg(["min", "median", "max"]).reset_index(),
               "exp1_new_flow_size")

    # 2. Обнаружение событий
    det = detection_table(df, dates, calibrated)
    save_table(det, "exp1_detection")

    # 3. Ложные сигналы на независимой реплике данных (seed 43), спокойный период
    rows = []
    replica = generate("seed43", seed=43)
    rdates = dt.report_dates(replica)[:12]
    rows += false_alarms(replica, rdates, label=SETTINGS[0][0])
    rows += false_alarms(replica, rdates, window=3, label=SETTINGS[1][0])
    rows += false_alarms(replica, rdates, window=3, thresholds=calibrated, label=SETTINGS[2][0])
    fa = pd.DataFrame(rows)
    save_table(fa, "exp1_false_alarms")

    # 4. Чувствительность к силе события E2 (POTREB, сумма выдачи)
    sens = []
    for strength in (0.0, 0.25, 0.5, 0.75, 1.0):
        d = df if strength == 1.0 else generate(f"e2_{strength}", e2_strength=strength)
        dd = dt.report_dates(d)
        for label, w, cal in SETTINGS:
            cfg = pl.DriftConfig(base_dates=dd[:6], products=["POTREB"], features=["amount_orig"],
                                 new_window=w, thresholds=dict(calibrated) if cal else {})
            m = pl.DriftMonitor(d, cfg).run(dd[6:24])            # до начала E3
            start = pd.Timestamp(EVENTS["E2"])
            new = pl.first_alarm(m, "POTREB", "amount_orig", "new", start)
            portf = pl.first_alarm(m, "POTREB", "amount_orig", "portfolio", start)
            pre = m[(m["metric"] == "psi") & (m["reference"] == "fixed") & (m["slice"] == "new")
                    & (m["report_date"] < start)]
            post = m[(m["metric"] == "psi") & (m["reference"] == "fixed")
                     & (m["report_date"] >= start)]
            sens.append({"e2_strength": strength, "setting": label,
                         "psi_new_after_e2_max": float(post[post["slice"] == "new"]["value"].max()),
                         "psi_portfolio_after_e2_max": float(post[post["slice"] == "portfolio"]["value"].max()),
                         "false_alarms_new_before_e2": int((pre["value"] >= pre["warn"]).sum()),
                         "lag_new_months": months_between(start, new),
                         "lag_portfolio_months": months_between(start, portf)})
    save_table(pd.DataFrame(sens), "exp1_sensitivity")

    # 5. Рисунок: PSI портфеля и потока новых выдач (POTREB)
    cfg = pl.DriftConfig(base_dates=dates[:6], products=["POTREB"], features=["amount_orig", "rate_orig"])
    curves = {}
    for w in (1, 3):
        cfg.new_window = w
        curves[w] = pl.DriftMonitor(df, cfg).run()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, f, title in zip(axes, ["amount_orig", "rate_orig"], ["Сумма выдачи", "Ставка на дату выдачи"]):
        for w, ls in ((1, ":"), (3, "-")):
            m = curves[w]
            m = m[(m["metric"] == "psi") & (m["reference"] == "fixed") & (m["feature"] == f)]
            n = m[m["slice"] == "new"]
            ax.plot(n["report_date"], n["value"], ls, color="#1565C0", lw=1.6,
                    label=f"новые выдачи, окно {w} мес.")
        p = m[m["slice"] == "portfolio"]
        ax.plot(p["report_date"], p["value"], "-", color="#C62828", lw=2, label="портфель")
        ax.axhline(0.1, color="k", lw=0.8, ls="--")
        ax.set_yscale("log"); ax.set_ylim(1e-4, 20)
        ax.set_title(title); ax.set_ylabel("PSI относительно базы (лог. шкала)")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        mark_events(ax)
    axes[0].legend(loc="lower right", fontsize=9, frameon=True)
    fig.autofmt_xdate()
    save(fig, "exp1_psi_potreb")

    # 6. Рисунок: фоновый PSI новых выдач и формула (4)
    noise = []
    base = dt.period(df, calm[:6])
    for p in pl.PRODUCTS:
        bn = base[(base["product"] == p) & base["is_new"]]
        x0 = pl.feature_values(bn, "amount_orig")
        edges = mt.quantile_edges(x0)
        for w in (1, 3):
            for d in calm[6:]:
                cur = dt.new_flow(df[df["product"] == p], d, w)
                v = mt.psi(x0, pl.feature_values(cur, "amount_orig"), edges)
                noise.append({"product": p, "window": w, "n": len(cur), "psi": v,
                              "expected": mt.psi_noise(len(edges) - 1, len(x0), len(cur))})
    nz = pd.DataFrame(noise)
    save_table(nz, "exp1_noise")
    fig, ax = plt.subplots(figsize=(7, 4))
    for w, mk in ((1, "o"), (3, "s")):
        g = nz[nz["window"] == w]
        ax.scatter(g["n"], g["psi"], marker=mk, s=22, alpha=0.75, label=f"окно {w} мес.")
    nn = np.linspace(nz["n"].min() * 0.9, nz["n"].max() * 1.05, 100)
    n_base = int(base[base["is_new"]].groupby("product", observed=True).size().median())
    ax.plot(nn, mt.psi_noise(10, n_base, nn), "k-", lw=1.2, label=f"формула (4), база {n_base} выдач")
    ax.axhline(0.1, color="k", lw=0.8, ls="--")
    ax.set_xlabel("Число новых выдач в разрезе"); ax.set_ylabel("PSI в спокойный период")
    comma(ax); ax.legend(frameon=False)
    save(fig, "exp1_noise")

    # 7. Винтажные кривые потребкредитов
    q = mg.vintage_curves(df, dpd_threshold=30, max_mob=12, product="POTREB", freq="Q", min_count=100)
    save_table(q.reset_index().astype({"issue_date": str}), "exp1_vintage")
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (cohort, row) in enumerate(q.iterrows()):
        r = row.dropna()
        if len(r) < 4:
            continue
        color = "#C62828" if cohort >= pd.Period("2026Q1") else ("#EF6C00" if cohort >= pd.Period("2025Q3") else "0.6")
        ax.plot(r.index, r.values * 100, color=color, lw=1.4 if color != "0.6" else 0.9)
    ax.plot([], [], color="0.6", label="поколения до E2")
    ax.plot([], [], color="#EF6C00", label="после E2")
    ax.plot([], [], color="#C62828", label="после E3")
    ax.set_xlabel("Месяцев с выдачи"); ax.set_ylabel("Доля с просрочкой свыше 30 дн., %")
    ax.legend(frameon=False)
    save(fig, "exp1_vintage")
    print(det.to_string()); print(fa.to_string()); print(pd.DataFrame(sens).to_string())


if __name__ == "__main__":
    main()
