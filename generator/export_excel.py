"""Выгрузка синтетического портфеля в Excel.

Создает:
  portfolio_snapshots_<год>.xlsx – по файлу на каждый год (листы «Срезы»,
                                  «Отчетные даты», «Словарь данных»); деление по годам
                                  нужно, чтобы каждый файл был меньше 25 МБ – предела
                                  загрузки через веб-интерфейс GitHub;
  sample_one_date.xlsx      – одна отчетная дата для быстрого просмотра.

Запуск:
  python generator/export_excel.py --data data
"""
import argparse
from pathlib import Path

import pandas as pd

DICTIONARY = [
    ("report_date", "дата", "Отчетная дата (конец месяца)"),
    ("contract_id", "целое", "Идентификатор договора, одинаковый на всех датах"),
    ("client_id", "целое", "Идентификатор клиента (ФЛ до 400 000, ЮЛ и ИП от 1 000 000)"),
    ("product", "категория", "Продукт: POTREB – потребительский кредит, IPOTEKA – ипотека, AUTO – автокредит, CARD – кредитная карта, MSB – кредит малому и среднему бизнесу"),
    ("borrower_type", "категория", "Тип заемщика: ФЛ, ЮЛ, ИП"),
    ("currency", "категория", "Валюта договора: RUB, CNY, USD"),
    ("rate_type", "категория", "Тип ставки: fixed – фиксированная, float – плавающая"),
    ("issue_date", "дата", "Дата выдачи; по месяцу выдачи строятся винтажи"),
    ("term_months", "целое", "Срок по договору, мес.; 0 – кредитная карта (возобновляемый лимит)"),
    ("amount_orig", "число", "Сумма выдачи, для карт – лимит, в валюте договора"),
    ("rate_orig", "число", "Ставка на дату выдачи, % годовых"),
    ("balance", "число", "Остаток основного долга на отчетную дату"),
    ("rate_current", "число", "Текущая ставка: меняется у плавающих и реструктурированных договоров"),
    ("remaining_term", "целое", "Оставшийся срок, мес."),
    ("months_on_book", "целое", "Месяцев с выдачи (срок жизни договора)"),
    ("is_new", "логическое", "Договор выдан в месяце отчетной даты – признак потока новых выдач"),
    ("dpd", "целое", "Дни просрочки"),
    ("dpd_bucket", "категория", "Интервал просрочки: 0 / 1-30 / 31-90 / 90+"),
    ("stage", "целое", "Стадия по МСФО (IFRS) 9: 3 – просрочка свыше 90 дн.; 2 – свыше 30 дн. или реструктуризация за 12 мес.; иначе 1"),
    ("restructured_12m", "логическое", "Реструктуризация за последние 12 месяцев"),
    ("term_bucket", "категория", "Интервал срока: <=12 / 13-60 / >60 / revolving (карта)"),
    ("expert_segment", "категория", "Экспертная группа: продукт | тип заемщика | группа валют (RUB/FX) | интервал срока | интервал просрочки. Используется только как эталон для сравнения с кластерами"),
]


def write_sheet(wb, name, df, fmt):
    ws = wb.add_worksheet(name)
    hdr = wb.add_format({"bold": True, "bg_color": "#D9E2F3", "border": 1})
    for j, col in enumerate(df.columns):
        ws.write(0, j, col, hdr)
        f = fmt.get(col)
        ws.set_column(j, j, max(10, min(40, len(col) + 4)), f)
    data = df.to_numpy(dtype=object)
    for i, row in enumerate(data, start=1):
        ws.write_row(i, 0, row)
    ws.freeze_panes(1, 0)
    ws.autofilter(0, 0, len(df), len(df.columns) - 1)
    return ws


def to_excel(path, frames):
    import xlsxwriter
    wb = xlsxwriter.Workbook(path, {"constant_memory": True, "default_date_format": "dd.mm.yyyy"})
    datef = wb.add_format({"num_format": "dd.mm.yyyy"})
    money = wb.add_format({"num_format": "# ##0.00"})
    pct = wb.add_format({"num_format": "0.00"})
    fmt = {"report_date": datef, "issue_date": datef, "amount_orig": money, "balance": money,
           "rate_orig": pct, "rate_current": pct, "key_rate": pct}
    for name, df in frames:
        write_sheet(wb, name, df, fmt)
    wb.close()


def prepare(m):
    m = m.copy()
    for c in ["report_date", "issue_date"]:
        m[c] = pd.to_datetime(m[c]).dt.to_pydatetime()
    for c in m.select_dtypes("category").columns:
        m[c] = m[c].astype(str)
    for c in ["amount_orig", "balance", "rate_orig", "rate_current"]:
        m[c] = m[c].round(2)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--sample-date", default="2026-12-31")
    a = ap.parse_args()
    d = Path(a.data)
    m = pd.read_parquet(d / "portfolio_snapshots.parquet")
    kr = pd.read_csv(d / "key_rate.csv", parse_dates=["report_date"])
    g = m.groupby("report_date", observed=True)
    dates = pd.DataFrame({"contracts": g.size(), "new_contracts": g["is_new"].sum()}).reset_index()
    dates["report_date"] = pd.to_datetime(dates["report_date"])
    dates["date_type"] = dates["report_date"].dt.month.map(lambda x: "конец квартала" if x % 3 == 0 else "обычная")
    dates = dates.merge(kr, on="report_date")[["report_date", "date_type", "key_rate", "contracts", "new_contracts"]]
    dates["report_date"] = dates["report_date"].dt.to_pydatetime()
    dic = pd.DataFrame(DICTIONARY, columns=["Поле", "Тип", "Описание"])

    mp = prepare(m)
    years = pd.to_datetime(m["report_date"]).dt.year
    dyears = pd.to_datetime(dates["report_date"]).dt.year
    for y in sorted(years.unique()):
        to_excel(d / f"portfolio_snapshots_{y}.xlsx",
                 [("Срезы", mp[years == y]), ("Отчетные даты", dates[dyears == y]), ("Словарь данных", dic)])
    one = mp[pd.to_datetime(m["report_date"]) == pd.Timestamp(a.sample_date)]
    to_excel(d / "sample_one_date.xlsx", [("Срез " + a.sample_date, one), ("Словарь данных", dic)])
    print(f"Excel: {len(mp):,} строк по {years.nunique()} годовым файлам, {len(one):,} в выборке на {a.sample_date}")


if __name__ == "__main__":
    main()
