"""Расчет мониторинга на последовательность отчетных дат."""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import clustering as cl
from . import data as dt
from . import metrics as mt
from .features import Scaler, raw_features

PRODUCTS = ["POTREB", "IPOTEKA", "AUTO", "CARD", "MSB"]
DRIFT_FEATURES = ["amount_orig", "rate_orig", "term_months"]


def feature_values(df: pd.DataFrame, feature: str) -> np.ndarray:
    """Значения признака для PSI: суммы логарифмируются (асимметричное распределение)."""
    if feature == "amount_orig":
        return np.log1p(df["amount_orig"].to_numpy(dtype=float))
    return df[feature].to_numpy(dtype=float)


def applicable(product: str, feature: str) -> bool:
    return not (product == "CARD" and feature == "term_months")   # у карт срок не определен


@dataclass
class DriftConfig:
    base_dates: list                      # фиксированный базовый период
    products: list = field(default_factory=lambda: list(PRODUCTS))
    features: list = field(default_factory=lambda: list(DRIFT_FEATURES))
    n_bins: int = 10
    new_window: int = 1                   # окно потока новых выдач, отчетных дат
    min_new: int = 500                    # правило из п. 2.1: меньше – окно 3 даты
    auto_window: bool = False
    thresholds: dict = field(default_factory=dict)   # (product, feature, slice, date_type) -> (warn, crit)


class DriftMonitor:
    """Оценка изменений в двух разрезах (портфель и новые выдачи) и по двум базам."""

    def __init__(self, df: pd.DataFrame, cfg: DriftConfig):
        self.df = df
        self.cfg = cfg
        self.dates = dt.report_dates(df)
        self.base = dt.period(df, cfg.base_dates)
        self.refs: dict = {}
        for p in cfg.products:
            bp = self.base[self.base["product"] == p]
            for f in cfg.features:
                if not applicable(p, f):
                    continue
                for s, part in (("portfolio", bp), ("new", bp[bp["is_new"]])):
                    x = feature_values(part, f)
                    edges = mt.quantile_edges(x, cfg.n_bins)
                    self.refs[(p, f, s)] = {"edges": edges, "values": x,
                                            "shares": mt.shares(x, edges), "n": len(x)}

    def window_for(self, date, product) -> int:
        if not self.cfg.auto_window:
            return self.cfg.new_window
        n = int(dt.new_flow(self.df[self.df["product"] == product], date, 1).shape[0])
        return 1 if n >= self.cfg.min_new else 3

    def slice_part(self, date, product, slice_type, window=None) -> pd.DataFrame:
        d = self.df[self.df["product"] == product]
        if slice_type == "portfolio":
            return dt.slice_at(d, date)
        return dt.new_flow(d, date, window or self.window_for(date, product))

    def thresholds(self, product, feature, slice_type, date) -> tuple[float, float]:
        key = (product, feature, slice_type, dt.date_type(date))
        return self.cfg.thresholds.get(key, (mt.PSI_WARN, mt.PSI_CRIT))

    def evaluate(self, date) -> pd.DataFrame:
        """Метрики на одну отчетную дату."""
        rows = []
        i = self.dates.index(pd.Timestamp(date))
        prev = self.dates[i - 1] if i > 0 else None
        for (p, f, s), ref in self.refs.items():
            w = self.window_for(date, p) if s == "new" else 1
            cur = feature_values(self.slice_part(date, p, s, w), f)
            if len(cur) == 0:
                continue
            warn, crit = self.thresholds(p, f, s, date)
            base_vals = {"fixed": ref["values"]}
            if prev is not None:
                base_vals["previous"] = feature_values(self.slice_part(prev, p, s, w), f)
            for rname, bv in base_vals.items():
                if len(bv) == 0:
                    continue
                edges = ref["edges"]
                value = mt.psi_from_shares(mt.shares(bv, edges), mt.shares(cur, edges))
                rows.append({"report_date": pd.Timestamp(date), "date_type": dt.date_type(date),
                             "product": p, "feature": f, "slice": s, "reference": rname,
                             "metric": "psi", "value": value, "n_obs": len(cur), "window": w,
                             "warn": warn, "crit": crit})
                rows.append({"report_date": pd.Timestamp(date), "date_type": dt.date_type(date),
                             "product": p, "feature": f, "slice": s, "reference": rname,
                             "metric": "ks", "value": mt.ks_stat(bv, cur), "n_obs": len(cur),
                             "window": w, "warn": np.nan, "crit": np.nan})
        return pd.DataFrame(rows)

    def run(self, dates=None) -> pd.DataFrame:
        dates = dates or [d for d in self.dates if d not in set(map(pd.Timestamp, self.cfg.base_dates))]
        return pd.concat([self.evaluate(d) for d in dates], ignore_index=True)

    def calibrate(self, calm_dates, q_warn=0.95, q_crit=0.99) -> pd.DataFrame:
        """Пороги по квантилям PSI для всех пар дат спокойного периода.

        Пары группируются по типу более поздней даты; если для типа даты
        пар меньше пяти, остаются общепринятые пороги.
        """
        calm = [pd.Timestamp(d) for d in calm_dates]
        rows = []
        for (p, f, s), ref in self.refs.items():
            vals = {"month": [], "quarter": []}
            parts = {d: feature_values(self.slice_part(d, p, s), f) for d in calm}
            for a, b in itertools.combinations(calm, 2):
                if len(parts[a]) and len(parts[b]):
                    v = mt.psi_from_shares(mt.shares(parts[a], ref["edges"]),
                                           mt.shares(parts[b], ref["edges"]))
                    vals[dt.date_type(b)].append(v)
            for t, v in vals.items():
                if len(v) >= 5:
                    w, c = mt.calibrate_thresholds(v, q_warn, q_crit)
                else:
                    w, c = mt.PSI_WARN, mt.PSI_CRIT
                self.cfg.thresholds[(p, f, s, t)] = (w, c)
                rows.append({"product": p, "feature": f, "slice": s, "date_type": t,
                             "n_pairs": len(v), "q95": np.quantile(v, q_warn) if v else np.nan,
                             "warn": w, "crit": c})
        return pd.DataFrame(rows)


def first_alarm(metrics: pd.DataFrame, product: str, feature: str, slice_type: str,
                after, reference: str = "fixed", level: str = "warn") -> pd.Timestamp | None:
    """Первая дата не раньше `after`, на которой PSI достиг порога."""
    m = metrics[(metrics["metric"] == "psi") & (metrics["product"] == product)
                & (metrics["feature"] == feature) & (metrics["slice"] == slice_type)
                & (metrics["reference"] == reference) & (metrics["report_date"] >= pd.Timestamp(after))]
    m = m[m["value"] >= m[level]].sort_values("report_date")
    return None if m.empty else m["report_date"].iloc[0]


@dataclass
class ClusterRun:
    labels: dict           # дата -> pd.Series(cluster, index=contract_id)
    table: pd.DataFrame    # по датам: ari_prev, silhouette, n_iter, restarted, new_clusters, seconds
    centers: dict


def run_clustering(df: pd.DataFrame, product: str | None, k: int, base_dates, mode: str = "transfer",
                   restart_dates=(), seed: int = 0, new_cluster_threshold: float = 1.0,
                   sample_silhouette: int = 3000) -> ClusterRun:
    """Кластеризация на каждую отчетную дату.

    mode='transfer' – перенос центров и сопоставление (предлагаемый метод);
    mode='restart'  – пересчет с нуля с новым начальным состоянием на каждую дату.
    restart_dates   – даты, на которых по сигналу дрейфа центры пересчитываются заново.
    """
    d = df if product is None else df[df["product"] == product]
    scaler = Scaler().fit(dt.period(d, base_dates))
    skm = cl.StableKMeans(k, new_cluster_threshold=new_cluster_threshold, seed=seed)
    restart_dates = set(pd.Timestamp(x) for x in restart_dates)
    labels, centers, rows = {}, {}, []
    prev = None
    for i, date in enumerate(dt.report_dates(d)):
        s = dt.slice_at(d, date)
        X = scaler.transform(s)
        t0 = time.perf_counter()
        if mode == "transfer":
            r = skm.step(X, restart=pd.Timestamp(date) in restart_dates)
            lab, cen, n_iter, restarted, new = r.labels, r.centers, r.n_iter, r.restarted, r.new_clusters
        else:
            lab, cen, n_iter = cl.restart_kmeans(X, k, seed=seed + i)
            restarted, new = True, []
        sec = time.perf_counter() - t0
        ser = pd.Series(lab, index=s["contract_id"].to_numpy())
        rows.append({"report_date": pd.Timestamp(date), "n": len(s), "n_iter": int(n_iter),
                     "restarted": restarted, "new_clusters": len(new), "seconds": sec,
                     "ari_prev": cl.ari_between_dates(prev, ser) if prev is not None else np.nan,
                     "silhouette": cl.silhouette(X, lab, sample_silhouette, seed),
                     "inertia": float(((X - cen[lab]) ** 2).sum())})
        labels[pd.Timestamp(date)] = ser
        centers[pd.Timestamp(date)] = cen
        prev = ser
    return ClusterRun(labels, pd.DataFrame(rows), centers)
