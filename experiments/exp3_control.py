"""Эксперимент 3. Контрольные карты агрегатов: технические сбои загрузки и
квартальные эффекты. Сравниваются общие границы и границы по типу отчетной даты.

Результаты:
  exp3_control.csv      – сигналы по рядам и вариантам границ;
  exp3_control.png      – карты для операций карточного процессинга и договоров ЮЛ.
"""
from __future__ import annotations

import pandas as pd

from common import DATA, comma, plt, save, save_table
from monitoring import data as dt, metrics as mt

INCIDENTS = {("Карточный процессинг", "Операции"): "2024-10-31",
             ("Кредитная система ЮЛ", "Договоры"): "2026-04-30"}


def main():
    log = dt.load_load_log(DATA / "load_log.csv")
    dates = sorted(log["report_date"].unique())
    base_dates = set(dates[:12])
    calm_end = pd.Timestamp("2025-02-28")     # до влияния E1 на объемы выдач
    rows, charts = [], {}
    for (src, ent), g in log.groupby(["source", "entity"]):
        g = g.sort_values("report_date").reset_index(drop=True)
        types = g["report_date"].map(dt.date_type)
        base = g["report_date"].isin(base_dates)
        for by_type in (False, True):
            ch = mt.control_chart(g["rows_loaded"], types, base, by_type=by_type)
            ch["report_date"] = g["report_date"]
            charts[(src, ent, by_type)] = ch
            alarms = ch[ch["out_of_control"]]
            inc = INCIDENTS.get((src, ent))
            true_alarm = alarms["report_date"].eq(pd.Timestamp(inc)).any() if inc else None
            other = alarms[~alarms["report_date"].eq(pd.Timestamp(inc))] if inc else alarms
            false = other[other["report_date"] <= calm_end]
            rows.append({"source": src, "entity": ent,
                         "limits": "по типу даты" if by_type else "общие",
                         "incident_date": inc, "incident_detected": true_alarm,
                         "false_alarms_calm": len(false),
                         "false_alarms_calm_quarter": int((false["date_type"] == "quarter").sum()),
                         "alarms_after_e1": int((other["report_date"] > calm_end).sum()),
                         "first_alarm_after_e1": other.loc[other["report_date"] > calm_end, "report_date"].min()})
    res = pd.DataFrame(rows)
    save_table(res, "exp3_control")

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    for row, key in enumerate(INCIDENTS):
        for col, by_type in enumerate((False, True)):
            ax = axes[row, col]
            ch = charts[(key[0], key[1], by_type)]
            ax.plot(ch["report_date"], ch["value"], "o-", color="#1565C0", ms=3, lw=1)
            q = ch["date_type"] == "quarter"
            ax.plot(ch.loc[q, "report_date"], ch.loc[q, "value"], "s", color="#EF6C00", ms=4,
                    label="конец квартала")
            for t, ls in (("month", "--"), ("quarter", ":")) if by_type else ((None, "--"),):
                sel = (ch["date_type"] == t) if t else pd.Series(True, index=ch.index)
                c = ch[sel].iloc[0]
                color = "#EF6C00" if t == "quarter" else "#C62828"
                ax.axhline(c["ucl"], color=color, ls=ls, lw=0.9)
                ax.axhline(c["lcl"], color=color, ls=ls, lw=0.9)
            ax.axvspan(min(base_dates), max(base_dates), color="0.9", zorder=0)
            out = ch[ch["out_of_control"]]
            ax.plot(out["report_date"], out["value"], "x", color="#C62828", ms=9, mew=2, label="сигнал")
            ax.set_title(f"{key[0]}, {key[1].lower()}: " + ("границы по типу даты" if by_type else "общие границы"),
                         fontsize=10)
            ax.set_ylabel("Загружено записей")
            comma(ax, digits=0)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.autofmt_xdate()
    save(fig, "exp3_control")

    print(res.to_string())


if __name__ == "__main__":
    main()
