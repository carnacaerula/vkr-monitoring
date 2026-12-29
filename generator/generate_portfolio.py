"""Генератор синтетического кредитного портфеля банка для ВКР
«Бесконечные данные в банковском секторе: проблема оценки и кластеризации».

Портфель моделируется помесячно. На каждую отчётную дату (конец месяца)
сохраняется срез всех действующих договоров — так же, как данные приходят
в хранилище МСФО. Старые срезы не меняются, новые добавляются: это и есть
«бесконечные» (постоянно пополняемые) данные.

В данные заложены известные события (дрейф), чтобы проверять методы оценки
изменений и кластеризации:

  E1  постепенное повышение ключевой ставки (условный сценарий, не реальная
      траектория Банка России) — меняются ставки новых выдач и плавающие
      ставки МСБ, сокращаются выдачи ипотеки, растёт риск;
  E2  резкое изменение условий выдачи потребкредитов (крупнее суммы,
      короче сроки, ниже риск) — сначала видно только в новых выдачах;
  E3  запуск «коротких займов» с высокой ставкой, которые формально
      учитываются в продукте «Потребительский кредит» — скрытая
      неоднородность внутри экспертной группы;
  Q   квартальные эффекты: списания и реструктуризации на конец квартала
      (обычная сезонность, источник ложных сигналов);
  T   технические сбои в журнале загрузок (неполная и повторная выгрузка).

Запуск:  python generate_portfolio.py --out data --seed 42
Параметры сценариев — в классе Config.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Параметры
# ---------------------------------------------------------------------------

PRODUCTS = ["POTREB", "IPOTEKA", "AUTO", "CARD", "MSB"]
PRODUCT_NAMES = {
    "POTREB": "Потребительский кредит",
    "IPOTEKA": "Ипотека",
    "AUTO": "Автокредит",
    "CARD": "Кредитная карта",
    "MSB": "Кредит МСБ",
}
# Источник (система-источник) для журнала загрузок
PRODUCT_SOURCE = {
    "POTREB": "Кредитная система ФЛ",
    "IPOTEKA": "Кредитная система ФЛ",
    "AUTO": "Кредитная система ФЛ",
    "CARD": "Карточный процессинг",
    "MSB": "Кредитная система ЮЛ",
}


@dataclass
class ProductParams:
    share: float              # доля в выдачах до событий
    amount_median: float      # медиана суммы выдачи (лимита для карт), руб.
    amount_sigma: float       # разброс ln(суммы)
    amount_min: float
    amount_max: float
    terms: list               # возможные сроки, мес. (для карт не используется)
    term_p: list
    spread: float             # надбавка к ключевой ставке, п.п.
    spread_sd: float
    p_miss: float             # вероятность пропустить платёж из «текущего» состояния, в мес.
    p_cure: float             # вероятность выйти из просрочки, в мес.
    p_prepay: float           # вероятность полного досрочного погашения, в мес.


@dataclass
class Config:
    seed: int = 42
    first_report: str = "2024-01-31"
    n_dates: int = 36                 # число отчётных дат в выгрузке
    burn_in: int = 60                 # месяцев «предыстории» до первой отчётной даты
    issuance_per_month: int = 400     # базовое число новых договоров в месяц (1200 — полный масштаб)
    key_rate_base: float = 7.5
    # E1: ключевая ставка по индексу отчётной даты t (0..n_dates-1); между точками — ступенька
    key_rate_path: dict = field(default_factory=lambda: {12: 9.5, 13: 11.5, 14: 13.0, 15: 15.0, 16: 16.0})
    e1_issuance_mult: float = 0.8     # общий объём выдач после t=14
    e1_ipoteka_share_mult: float = 0.5
    e1_risk_mult: float = 1.15        # рост вероятности пропуска платежа после t=14
    # E2: изменение условий выдачи потребкредитов
    e2_start: int = 18
    e2_strength: float = 1.0          # 0 — события нет, 1 — базовый сценарий, >1 — сильнее
    # E3: запуск коротких займов внутри продукта POTREB
    e3_start: int = 24
    e3_share: float = 0.40            # доля коротких займов в выдачах POTREB
    # Квартальные эффекты
    q_restructure_share: float = 0.25  # доля договоров с просрочкой 31–90 дн., реструктуризируемых на конец квартала
    q_writeoff_dpd: int = 360          # списание на конец квартала при такой просрочке
    # Технические сбои в журнале загрузок: (t, источник, сущность, множитель)
    load_incidents: list = field(default_factory=lambda: [
        [9, "Карточный процессинг", "Операции", 0.55],
        [27, "Кредитная система ЮЛ", "Договоры", 2.0],
    ])
    products: dict = field(default_factory=lambda: {
        "POTREB": ProductParams(0.38, 300_000, 0.6, 30_000, 5_000_000, [12, 24, 36, 48, 60], [.10, .25, .30, .15, .20], 9.0, 2.0, 0.022, 0.25, 0.020),
        "IPOTEKA": ProductParams(0.15, 4_500_000, 0.5, 800_000, 40_000_000, [120, 180, 240, 300], [.15, .30, .30, .25], 2.5, 1.0, 0.006, 0.35, 0.008),
        "AUTO": ProductParams(0.15, 1_500_000, 0.45, 300_000, 10_000_000, [36, 48, 60, 72, 84], [.15, .25, .30, .15, .15], 5.0, 1.5, 0.012, 0.30, 0.015),
        "CARD": ProductParams(0.17, 150_000, 0.6, 20_000, 2_000_000, [0], [1.0], 20.0, 4.0, 0.026, 0.25, 0.010),
        "MSB": ProductParams(0.15, 8_000_000, 1.0, 500_000, 300_000_000, [12, 24, 36, 60], [.25, .30, .30, .15], 4.0, 1.5, 0.016, 0.25, 0.015),
    })


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def month_ends(first: str, n: int, offset: int = 0) -> pd.DatetimeIndex:
    start = pd.Timestamp(first) + pd.offsets.MonthEnd(offset)
    return pd.date_range(start, periods=n, freq="ME")


def key_rate_at(t: int, cfg: Config) -> float:
    rate = cfg.key_rate_base
    for tt in sorted(cfg.key_rate_path):
        if t >= tt:
            rate = cfg.key_rate_path[tt]
    return rate


def annuity_payment(balance, rate_pct, months):
    r = rate_pct / 1200.0
    months = np.maximum(months, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pay = np.where(r > 0, balance * r / (1 - (1 + r) ** (-months)), balance / months)
    return pay


def dpd_bucket(dpd):
    return np.select([dpd == 0, dpd <= 30, dpd <= 90], ["0", "1-30", "31-90"], "90+")


def term_bucket(term):
    return np.select([term == 0, term <= 12, term <= 60], ["revolving", "<=12", "13-60"], ">60")


# ---------------------------------------------------------------------------
# Генератор
# ---------------------------------------------------------------------------

class PortfolioSimulator:
    """Помесячная симуляция портфеля. Состояние хранится столбцами numpy."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.next_id = 1
        self.cols: dict[str, np.ndarray] = {}
        self.contracts_rows: list[pd.DataFrame] = []
        self.truth_rows: list[pd.DataFrame] = []
        self.n_clients_fl = 400_000
        self.n_clients_ul = 40_000

    # --- выдачи -------------------------------------------------------------
    def _issuance_mix(self, t: int):
        cfg = self.cfg
        shares = {p: cfg.products[p].share for p in PRODUCTS}
        n = cfg.issuance_per_month
        if t >= 14:
            n *= cfg.e1_issuance_mult
            shares["IPOTEKA"] *= cfg.e1_ipoteka_share_mult
        tot = sum(shares.values())
        shares = {p: s / tot for p, s in shares.items()}
        return n, shares

    def _issue(self, t: int, date: pd.Timestamp):
        cfg, rng = self.cfg, self.rng
        n, shares = self._issuance_mix(t)
        # сезонность: декабрь выше, январь ниже
        n *= {12: 1.2, 1: 0.8}.get(date.month, 1.0)
        n = rng.poisson(n)
        product = rng.choice(PRODUCTS, size=n, p=[shares[p] for p in PRODUCTS])
        key = key_rate_at(t, cfg)

        amount = np.empty(n)
        term = np.zeros(n, dtype=int)
        rate = np.empty(n)
        p_miss = np.empty(n)
        p_cure = np.empty(n)
        p_prepay = np.empty(n)
        sub = np.array(["STANDARD"] * n, dtype=object)
        regime = np.array(["base"] * n, dtype=object)
        risk_mult = np.ones(n)
        rate_type = np.array(["fixed"] * n, dtype=object)
        borrower = np.array(["ФЛ"] * n, dtype=object)
        currency = np.array(["RUB"] * n, dtype=object)

        for p in PRODUCTS:
            idx = np.where(product == p)[0]
            if idx.size == 0:
                continue
            pp = cfg.products[p]
            med, sig = pp.amount_median, pp.amount_sigma
            terms, term_p = pp.terms, pp.term_p
            rmult = np.ones(idx.size)

            if p == "POTREB" and t >= cfg.e2_start and cfg.e2_strength > 0:
                s = cfg.e2_strength
                med = med * (1 + 0.4 * s)
                term_p = list(np.array(term_p) * (1 - min(s, 1.5) / 1.5)
                              + np.array([.30, .45, .25, 0, 0]) * (min(s, 1.5) / 1.5))
                term_p = list(np.array(term_p) / np.sum(term_p))
                rmult *= (1 - 0.3 * min(s, 1.5))
                regime[idx] = "e2_tightened"

            amount[idx] = np.clip(rng.lognormal(np.log(med), sig, idx.size), pp.amount_min, pp.amount_max)
            term[idx] = rng.choice(terms, size=idx.size, p=term_p)
            if p == "CARD":
                rate[idx] = 20.0 + 0.9 * key + rng.normal(0, pp.spread_sd, idx.size)
            else:
                rate[idx] = key + pp.spread + rng.normal(0, pp.spread_sd, idx.size)
            p_miss[idx] = pp.p_miss
            p_cure[idx] = pp.p_cure
            p_prepay[idx] = pp.p_prepay

            if p == "MSB":
                borrower[idx] = rng.choice(["ЮЛ", "ИП"], size=idx.size, p=[0.7, 0.3])
                # до первой отчётной даты бывают выдачи в USD; после — только RUB и CNY
                cur_p = [0.85, 0.10, 0.05] if t < 0 else [0.88, 0.12, 0.0]
                currency[idx] = rng.choice(["RUB", "CNY", "USD"], size=idx.size, p=cur_p)
                is_rub = currency[idx] == "RUB"
                rate_type[idx[is_rub]] = "float"
                fx = idx[~is_rub]
                rate[fx] = 6.0 + rng.normal(0, 1.5, fx.size)
                # валютные кредиты МСБ крупнее
                amount[fx] *= 2.0

            if p == "POTREB" and t >= cfg.e3_start:
                short = idx[rng.random(idx.size) < cfg.e3_share]
                sub[short] = "SHORT"
                regime[short] = "e3_short"
                amount[short] = np.clip(rng.lognormal(np.log(60_000), 0.45, short.size), 10_000, 250_000)
                term[short] = rng.choice([3, 6, 9, 12], size=short.size, p=[.3, .3, .2, .2])
                rate[short] = key + 25.0 + rng.normal(0, 3.0, short.size)
                p_prepay[short] = 0.08
                rmult_full = np.ones(n)
                rmult_full[idx] = rmult
                rmult_full[short] = 3.0
                rmult = rmult_full[idx]

            if t >= 14:
                rmult = rmult * cfg.e1_risk_mult
            risk_mult[idx] = rmult

        rate = np.round(np.clip(rate, 0.1, 80.0), 2)
        ids = np.arange(self.next_id, self.next_id + n)
        self.next_id += n
        issue_dates = [date - pd.offsets.MonthBegin(1) + pd.Timedelta(days=int(d))
                       for d in rng.integers(0, date.day, n)]
        clients = np.where(borrower == "ФЛ",
                           rng.integers(1, self.n_clients_fl, n),
                           1_000_000 + rng.integers(1, self.n_clients_ul, n))

        static = pd.DataFrame({
            "contract_id": ids,
            "client_id": clients,
            "product": product,
            "product_name": [PRODUCT_NAMES[p] for p in product],
            "borrower_type": borrower,
            "currency": currency,
            "issue_date": pd.to_datetime(issue_dates).normalize(),
            "term_months": term,
            "amount_orig": np.round(amount, 2),
            "rate_orig": rate,
            "rate_type": rate_type,
        })
        self.contracts_rows.append(static)
        self.truth_rows.append(pd.DataFrame({
            "contract_id": ids, "sub_product": sub, "issuance_regime": regime,
            "risk_mult": np.round(risk_mult, 3)}))

        is_card = product == "CARD"
        util = np.where(is_card, rng.uniform(0.2, 0.7, n), 1.0)
        balance = np.where(is_card, amount * util, amount)
        new = {
            "contract_id": ids,
            "product": product.astype(object),
            "rate_type": rate_type,
            "issue_t": np.full(n, t),
            "balance": balance,
            "limit": np.where(is_card, amount, 0.0),
            "rate": rate.astype(float),
            "spread": np.where(rate_type == "float", rate - key, 0.0),
            "remaining": term.astype(int),
            "missed": np.zeros(n, dtype=int),
            "restructured_t": np.full(n, -10_000),
            "p_miss": p_miss * risk_mult,
            "p_cure": np.clip(p_cure / np.sqrt(risk_mult), 0.05, 0.9),
            "p_prepay": p_prepay,
        }
        if not self.cols:
            self.cols = new
        else:
            for k in self.cols:
                self.cols[k] = np.concatenate([self.cols[k], new[k]])

    # --- месячная динамика ---------------------------------------------------
    def _step_existing(self, t: int, date: pd.Timestamp):
        """Платежи, просрочка, погашения за месяц для договоров, выданных ранее."""
        c, rng, cfg = self.cols, self.rng, self.cfg
        if not c or c["balance"].size == 0:
            return
        n = c["balance"].size
        key = key_rate_at(t, cfg)
        fl = c["rate_type"] == "float"
        c["rate"][fl] = np.round(key + c["spread"][fl], 2)

        current = c["missed"] == 0
        miss_now = np.where(current, rng.random(n) < c["p_miss"],
                            rng.random(n) > c["p_cure"])
        # из глубокой просрочки почти не выходят
        miss_now |= (c["missed"] >= 4) & (rng.random(n) < 0.9)

        pays = ~miss_now
        is_card = c["product"] == "CARD"
        # плановый платёж по аннуитету
        pay = annuity_payment(c["balance"], c["rate"], c["remaining"])
        interest = c["balance"] * c["rate"] / 1200.0
        principal = np.clip(pay - interest, 0, c["balance"])
        amort = pays & ~is_card
        c["balance"] = np.where(amort, c["balance"] - principal, c["balance"])
        c["remaining"] = np.where(amort, c["remaining"] - 1, c["remaining"])
        # частичное досрочное погашение
        part = amort & (rng.random(n) < 0.03)
        c["balance"][part] *= rng.uniform(0.7, 0.9, part.sum())
        # карты: случайное изменение использования лимита
        util = np.clip(c["balance"] / np.maximum(c["limit"], 1) + rng.normal(0, 0.08, n), 0.0, 1.0)
        c["balance"] = np.where(is_card & pays, util * c["limit"], c["balance"])

        c["missed"] = np.where(miss_now, c["missed"] + 1, 0)

        # квартальные реструктуризации (только у договоров с просрочкой 31–90 дн.)
        if date.month in (3, 6, 9, 12):
            cand = (c["missed"] >= 2) & (c["missed"] <= 3) & ~is_card
            rs = cand & (rng.random(n) < cfg.q_restructure_share)
            c["missed"][rs] = 0
            c["remaining"][rs] += 12
            c["rate"][rs] = np.round(np.maximum(c["rate"][rs] - 2.0, 1.0), 2)
            c["spread"][rs & fl] -= 2.0
            c["restructured_t"][rs] = t

        # закрытие договоров
        prepay = (rng.random(n) < c["p_prepay"]) & (c["missed"] == 0)
        matured = (~is_card) & ((c["remaining"] <= 0) | (c["balance"] < 100))
        card_close = is_card & (rng.random(n) < 0.01) & (c["missed"] == 0)
        dpd_days = c["missed"] * 30
        writeoff = (date.month in (3, 6, 9, 12)) & (dpd_days >= cfg.q_writeoff_dpd)
        hard_writeoff = c["missed"] >= 18
        keep = ~(prepay | matured | card_close | writeoff | hard_writeoff)
        for k in c:
            c[k] = c[k][keep]

    def _snapshot(self, t: int, date: pd.Timestamp) -> pd.DataFrame:
        c, rng = self.cols, self.rng
        n = c["balance"].size
        missed = c["missed"]
        dpd = np.where(missed == 0, 0, (missed - 1) * 30 + rng.integers(1, 31, n))
        restr_recent = (t - c["restructured_t"]) < 12
        stage = np.select([dpd > 90, (dpd > 30) | restr_recent], [3, 2], 1)
        return pd.DataFrame({
            "report_date": date,
            "contract_id": c["contract_id"],
            "balance": np.round(c["balance"], 2),
            "rate_current": np.round(c["rate"], 2),
            "remaining_term": np.where(c["product"] == "CARD", 0, c["remaining"]),
            "dpd": dpd.astype(int),
            "stage": stage.astype(int),
            "restructured_12m": restr_recent,
            "months_on_book": (t - c["issue_t"]).astype(int),
            "is_new": c["issue_t"] == t,
        })

    def run(self) -> dict[str, pd.DataFrame]:
        cfg = self.cfg
        all_dates = month_ends(cfg.first_report, cfg.burn_in + cfg.n_dates, offset=-cfg.burn_in)
        snaps = []
        for i, date in enumerate(all_dates):
            t = i - cfg.burn_in
            self._step_existing(t, date)
            self._issue(t, date)
            if t >= 0:
                snaps.append(self._snapshot(t, date))
        contracts = pd.concat(self.contracts_rows, ignore_index=True)
        truth = pd.concat(self.truth_rows, ignore_index=True)
        snap = pd.concat(snaps, ignore_index=True)
        # в выгрузку попадают только договоры, присутствующие хотя бы в одном срезе
        used = snap["contract_id"].unique()
        contracts = contracts[contracts["contract_id"].isin(used)].reset_index(drop=True)
        truth = truth[truth["contract_id"].isin(used)].reset_index(drop=True)
        return {"contracts": contracts, "truth": truth, "snapshots": snap}


# ---------------------------------------------------------------------------
# Витрина срезов, экспертная сегментация, журнал загрузок
# ---------------------------------------------------------------------------

def build_mart(snap: pd.DataFrame, contracts: pd.DataFrame) -> pd.DataFrame:
    """Срезы + статические атрибуты + экспертная сегментация (эталон для сравнения)."""
    m = snap.merge(contracts, on="contract_id", how="left")
    m["dpd_bucket"] = dpd_bucket(m["dpd"].to_numpy())
    m["term_bucket"] = term_bucket(m["term_months"].to_numpy())
    m["currency_group"] = np.where(m["currency"] == "RUB", "RUB", "FX")
    m["expert_segment"] = (m["product"] + "|" + m["borrower_type"] + "|" + m["currency_group"]
                           + "|" + m["term_bucket"] + "|DPD " + m["dpd_bucket"])
    cols = ["report_date", "contract_id", "client_id", "product", "borrower_type",
            "currency", "rate_type", "issue_date", "term_months", "amount_orig", "rate_orig",
            "balance", "rate_current", "remaining_term", "months_on_book", "is_new",
            "dpd", "dpd_bucket", "stage", "restructured_12m", "term_bucket",
            "expert_segment"]
    m = m[cols].sort_values(["report_date", "contract_id"]).reset_index(drop=True)
    for c in ["product", "borrower_type", "currency", "rate_type",
              "dpd_bucket", "term_bucket", "expert_segment"]:
        m[c] = m[c].astype("category")
    return m


def build_load_log(mart: pd.DataFrame, cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    """Журнал загрузок: число загруженных записей по дате, источнику и сущности."""
    m = mart.assign(source=mart["product"].map(PRODUCT_SOURCE).astype(str))
    rows = []
    dates = sorted(m["report_date"].unique())
    for t, d in enumerate(dates):
        q_end = pd.Timestamp(d).month in (3, 6, 9, 12)
        sub = m[m["report_date"] == d]
        for src, g in sub.groupby("source"):
            n_contracts = len(g)
            n_new_or_changed = int(g["is_new"].sum() + (g["dpd"] > 0).sum() + 0.05 * n_contracts)
            n_accounts = int(n_contracts * 1.6)
            n_ops = int((g["dpd"] == 0).sum() * 2.2 * (1.35 if q_end else 1.0))
            ent = {"Договоры": n_new_or_changed, "Остатки по счетам": n_accounts, "Операции": n_ops}
            for e, v in ent.items():
                v = int(v * rng.normal(1.0, 0.02))
                for it, isrc, ient, mult in cfg.load_incidents:
                    if it == t and isrc == src and ient == e:
                        v = int(v * mult)
                rows.append({"report_date": pd.Timestamp(d), "source": src, "entity": e,
                             "rows_loaded": v, "is_quarter_end": q_end})
    return pd.DataFrame(rows)


def build_events(cfg: Config, dates: pd.DatetimeIndex) -> pd.DataFrame:
    d = lambda t: dates[t].date().isoformat()
    ev = [
        ["E1", "Постепенное повышение ключевой ставки (условный сценарий)", d(12), d(16),
         "Ставки новых выдач и плавающие ставки МСБ растут; выдачи ипотеки x0,5; общий объём выдач x0,8 и рост риска с " + d(14)],
        ["E2", "Изменение условий выдачи потребкредитов", d(cfg.e2_start), "",
         f"POTREB новые выдачи: суммы x{1 + 0.4 * cfg.e2_strength:.2f}, сроки короче, риск ниже; сила {cfg.e2_strength}"],
        ["E3", "Запуск коротких займов внутри продукта POTREB", d(cfg.e3_start), "",
         f"{int(cfg.e3_share * 100)}% новых POTREB: 10–250 тыс. руб., 3–12 мес., ставка ключевая+25 п.п., риск x3"],
        ["Q", "Квартальные эффекты", "каждый конец квартала", "",
         "Списание договоров с просрочкой от 360 дн.; реструктуризация части договоров с просрочкой 31–90 дн.; рост операций в журнале загрузок"],
    ]
    for it, src, ent, mult in cfg.load_incidents:
        kind = "Неполная выгрузка" if mult < 1 else "Повторная загрузка"
        ev.append([f"T{it}", f"{kind}: {src}, {ent}", d(it), "", f"rows_loaded x{mult} только в журнале загрузок"])
    return pd.DataFrame(ev, columns=["event_id", "event", "start_date", "end_date", "description"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--issuance", type=int, default=None, help="базовые выдачи в месяц")
    ap.add_argument("--e2-strength", type=float, default=None, help="сила события E2 (0 — отключить)")
    ap.add_argument("--csv", action="store_true", help="дополнительно сохранить витрину в CSV")
    args = ap.parse_args()

    cfg = Config(seed=args.seed)
    if args.issuance:
        cfg.issuance_per_month = args.issuance
    if args.e2_strength is not None:
        cfg.e2_strength = args.e2_strength

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = PortfolioSimulator(cfg)
    res = sim.run()
    mart = build_mart(res["snapshots"], res["contracts"])
    dates = month_ends(cfg.first_report, cfg.n_dates)
    load_log = build_load_log(mart, cfg, np.random.default_rng(cfg.seed + 1))
    events = build_events(cfg, dates)
    key_rate = pd.DataFrame({"report_date": dates,
                             "key_rate": [key_rate_at(t, cfg) for t in range(cfg.n_dates)]})

    mart.to_parquet(out / "portfolio_snapshots.parquet", index=False)
    res["contracts"].to_parquet(out / "contracts.parquet", index=False)
    res["truth"].to_csv(out / "ground_truth.csv", index=False)
    load_log.to_csv(out / "load_log.csv", index=False)
    events.to_csv(out / "events.csv", index=False)
    key_rate.to_csv(out / "key_rate.csv", index=False)
    cfg_dict = asdict(cfg)
    (out / "config.json").write_text(json.dumps(cfg_dict, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if args.csv:
        mart.to_csv(out / "portfolio_snapshots.csv", index=False)
    print(f"Срезов: {mart['report_date'].nunique()}, строк: {len(mart):,}, договоров: {mart['contract_id'].nunique():,}")


if __name__ == "__main__":
    main()
