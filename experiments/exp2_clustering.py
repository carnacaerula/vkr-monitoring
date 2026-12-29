"""Эксперимент 2. Проверка гипотезы Г2: k-means с переносом центров дает более
устойчивое во времени разбиение, чем пересчет с нуля, при сопоставимом качестве.
Сравнение кластеров с заложенной структурой данных и экспертной сегментацией.

Результаты:
  exp2_choose_k.csv / .png    – выбор k (метод «локтя», силуэт);
  exp2_dendrogram.png         – дендрограмма метода Уорда;
  exp2_stability.csv          – устойчивость и качество по датам и режимам (POTREB);
  exp2_summary.csv            – сводка по режимам и продуктам;
  exp2_ground_truth.csv       – восстановление коротких займов (E3);
  exp2_expert.csv             – сравнение с экспертной сегментацией;
  exp2_profile.csv, exp2_tree.txt – профиль кластеров и описание деревом решений;
  exp2_migration.csv / .png   – матрица миграции между кластерами;
  exp2_stability.png          – устойчивость во времени.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from sklearn.metrics import adjusted_rand_score

from common import DATA, RESULTS, comma, load_main, mark_events, plt, save, save_table
from monitoring import clustering as cl, data as dt, features as fe, migration as mg, pipeline as pl

MODES = {"restart": "пересчет с нуля",
         "transfer": "перенос центров",
         "transfer_signal": "перенос центров + пересчет по сигналу"}


def signal_dates(product="POTREB"):
    """Даты первых сигналов по потоку новых выдач из эксперимента 1
    (окно 3 мес., калиброванные пороги) – на них центры пересчитываются заново."""
    det = pd.read_csv(RESULTS / "exp1_detection.csv")
    det = det[(det["product"] == product) & (det["setting"].str.contains("калиброванные"))]
    return sorted(det.groupby("event")["first_alarm_new"].min().dropna().map(pd.Timestamp))


def run_modes(df, product, k, base, restarts):
    out = {}
    for mode in MODES:
        if mode == "restart":
            out[mode] = pl.run_clustering(df, product, k, base, mode="restart")
        elif mode == "transfer":
            out[mode] = pl.run_clustering(df, product, k, base, mode="transfer")
        else:
            out[mode] = pl.run_clustering(df, product, k, base, mode="transfer", restart_dates=restarts)
        t = out[mode].table
        dates = sorted(out[mode].labels)
        t["label_consistency"] = [np.nan] + [mg.diagonal_share(out[mode].labels[a], out[mode].labels[b])
                                             for a, b in zip(dates[:-1], dates[1:])]
    return out


def summary(runs, product):
    rows = []
    for mode, r in runs.items():
        t = r.table.iloc[1:]
        rows.append({"product": product, "mode": MODES[mode],
                     "ari_mean": t["ari_prev"].mean(), "ari_min": t["ari_prev"].min(),
                     "label_consistency_mean": t["label_consistency"].mean(),
                     "label_consistency_min": t["label_consistency"].min(),
                     "silhouette_mean": r.table["silhouette"].mean(),
                     "iterations_mean": r.table["n_iter"].mean(),
                     "seconds_total": r.table["seconds"].sum()})
    return rows


def main():
    df = load_main()
    dates = dt.report_dates(df)
    base = dates[:6]
    gt = pd.read_csv(DATA / "ground_truth.csv").set_index("contract_id")
    P = df[df["product"] == "POTREB"]

    # 1. Выбор k на базовом периоде (POTREB)
    scaler = fe.Scaler().fit(dt.period(P, base))
    Xb = scaler.transform(dt.slice_at(P, base[-1]))
    ck = cl.choose_k(Xb)
    k = cl.suggest_k(ck)
    ck["chosen"] = ck["k"] == k
    save_table(ck, "exp2_choose_k")
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ck["k"], ck["inertia"], "o-", color="#1565C0", label="инерция J")
    ax1.set_xlabel("Число кластеров k"); ax1.set_ylabel("Инерция J (формула 7)")
    ax2 = ax1.twinx()
    ax2.plot(ck["k"], ck["silhouette"], "s--", color="#C62828", label="средний силуэт")
    ax2.set_ylabel("Средний силуэт (формула 8)"); ax2.grid(False); comma(ax2, digits=3)
    ax1.axvline(k, color="0.5", lw=0.8)
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right")
    save(fig, "exp2_choose_k")

    Z = cl.ward_linkage(Xb, sample=1500)
    fig, ax = plt.subplots(figsize=(8, 4))
    dendrogram(Z, ax=ax, truncate_mode="lastp", p=30, no_labels=True, color_threshold=Z[-k + 1, 2])
    ax.set_ylabel("Расстояние объединения (метод Уорда)"); ax.grid(False)
    save(fig, "exp2_dendrogram")

    # k, который выбрался бы заново после E3 (справочно)
    k_e3 = cl.suggest_k(cl.choose_k(scaler.transform(dt.slice_at(P, dates[-1]))))

    # 2. Устойчивость и качество: три режима, POTREB
    restarts = signal_dates("POTREB")
    runs = run_modes(df, "POTREB", k, base, restarts)
    stab = pd.concat([r.table.assign(mode=MODES[m]) for m, r in runs.items()], ignore_index=True)
    save_table(stab, "exp2_stability")
    rows = summary(runs, "POTREB")

    # 3. Остальные продукты: свое k по базовому периоду, без пересчета по сигналу
    for p in ["IPOTEKA", "AUTO", "CARD", "MSB"]:
        d = df[df["product"] == p]
        sc = fe.Scaler().fit(dt.period(d, base))
        kp = cl.suggest_k(cl.choose_k(sc.transform(dt.slice_at(d, base[-1]))))
        r = {m: pl.run_clustering(df, p, kp, base, mode=m) for m in ("restart", "transfer")}
        for m, rr in r.items():
            ds = sorted(rr.labels)
            rr.table["label_consistency"] = [np.nan] + [mg.diagonal_share(rr.labels[a], rr.labels[b])
                                                        for a, b in zip(ds[:-1], ds[1:])]
        rows += [dict(x, k=kp) for x in summary(r, p)]
    sm = pd.DataFrame(rows)
    sm.loc[sm["product"] == "POTREB", "k"] = k
    save_table(sm, "exp2_summary")

    # 4. Восстановление коротких займов (заложенная структура E3)
    gtr = []
    for m, r in runs.items():
        for d in [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30"), dates[-1]]:
            lab = r.labels[d]
            sub = gt.loc[lab.index, "sub_product"]
            short = sub == "SHORT"
            ct = pd.crosstab(lab, sub)
            best = ct["SHORT"].idxmax() if "SHORT" in ct else None
            gtr.append({"mode": MODES[m], "report_date": d.date(),
                        "ari_sub_product": adjusted_rand_score(sub, lab),
                        "short_in_best_cluster": float(ct.loc[best, "SHORT"] / short.sum()) if best is not None else np.nan,
                        "best_cluster_purity": float(ct.loc[best, "SHORT"] / ct.loc[best].sum()) if best is not None else np.nan,
                        "short_contracts": int(short.sum())})
    gtr = pd.DataFrame(gtr)
    save_table(gtr, "exp2_ground_truth")

    # 5. Сравнение с экспертной сегментацией
    r = runs["transfer_signal"]
    exp_rows = []
    for d in [base[-1], pd.Timestamp("2025-12-31"), dates[-1]]:
        s = dt.slice_at(P, d).set_index("contract_id")
        lab = r.labels[d]
        seg = s.loc[lab.index, "expert_segment"].astype(str)
        ct = pd.crosstab(seg, lab)
        top_share = ct.max(axis=1) / ct.sum(axis=1)
        exp_rows.append({"report_date": d.date(), "ari_expert": adjusted_rand_score(seg, lab),
                         "expert_groups": len(ct), "clusters": lab.nunique(),
                         "groups_split": int((top_share < 0.8).sum()),
                         "contracts_in_split_groups": float(ct[top_share < 0.8].sum().sum() / ct.sum().sum())})
    target = "POTREB|ФЛ|RUB|<=12|DPD 0"
    for d in [pd.Timestamp("2025-12-31"), dates[-1]]:
        s = dt.slice_at(P, d).set_index("contract_id")
        g = s[s["expert_segment"] == target]
        lab = r.labels[d].loc[g.index]
        sub = gt.loc[g.index, "sub_product"]
        tab = pd.crosstab(lab, sub).reset_index()
        tab.insert(0, "report_date", d.date())
        tab.insert(1, "expert_segment", target)
        save_table(tab, f"exp2_expert_group_{d:%Y_%m}")
        exp_rows.append({"report_date": d.date(), "ari_expert": np.nan, "expert_groups": 1,
                         "clusters": lab.nunique(), "groups_split": np.nan,
                         "contracts_in_split_groups": np.nan,
                         "target_group_size": len(g), "target_rate_iqr": float(g["rate_orig"].quantile(.75) - g["rate_orig"].quantile(.25)),
                         "target_short_share": float((sub == "SHORT").mean())})
    save_table(pd.DataFrame(exp_rows), "exp2_expert")

    # 6. Профиль кластеров и описание деревом решений (последняя дата)
    s = dt.slice_at(P, dates[-1])
    lab = r.labels[dates[-1]].loc[s["contract_id"]].to_numpy()
    prof = cl.cluster_profile(s, lab).reset_index()
    save_table(prof, "exp2_profile")
    raw = fe.raw_features(s)
    raw["amount_orig"] = s["amount_orig"].to_numpy()
    raw = raw.drop(columns=["log_amount"])
    acc, rules = cl.describe_clusters(raw, lab, max_depth=3)
    (RESULTS / "exp2_tree.txt").write_text(f"Доля верно описанных договоров: {acc:.3f}\n\n{rules}", encoding="utf-8")

    # 7. Матрица миграции между кластерами (до и после пересчета по сигналу E3)
    e3 = [d for d in restarts if d >= pd.Timestamp("2026-01-31")]
    d1 = e3[0] if e3 else dates[-1]
    i = dates.index(d1)
    mm = mg.migration_matrix(r.labels[dates[i - 1]], r.labels[d1])
    save_table(mm.reset_index().rename(columns={"from": "cluster_from"}), "exp2_migration")
    mm2 = mg.migration_matrix(r.labels[dates[i - 2]], r.labels[dates[i - 1]])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, m, t in zip(axes, [mm2, mm], [f"{dates[i-2]:%m.%Y} → {dates[i-1]:%m.%Y}",
                                          f"{dates[i-1]:%m.%Y} → {d1:%m.%Y} (пересчет)"]):
        im = ax.imshow(m.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(m.shape[1]), [str(c) for c in m.columns])
        ax.set_yticks(range(m.shape[0]), [str(c) for c in m.index])
        for a in range(m.shape[0]):
            for b in range(m.shape[1]):
                ax.text(b, a, f"{m.iat[a, b]:.2f}".replace(".", ","), ha="center", va="center",
                        color="white" if m.iat[a, b] > 0.5 else "black", fontsize=9)
        ax.set_xlabel("Кластер на текущей дате"); ax.set_ylabel("Кластер на прошлой дате")
        ax.set_title(t); ax.grid(False)
    save(fig, "exp2_migration")

    # 8. Рисунок устойчивости
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"restart": "#9E9E9E", "transfer": "#1565C0", "transfer_signal": "#2E7D32"}
    for m, rr in runs.items():
        t = rr.table
        axes[0].plot(t["report_date"], t["ari_prev"], "-", color=colors[m], lw=1.5, label=MODES[m])
        axes[1].plot(t["report_date"], t["label_consistency"], "-", color=colors[m], lw=1.5, label=MODES[m])
    axes[0].set_ylabel("ARI с предыдущей датой"); axes[1].set_ylabel("Доля договоров с тем же номером кластера")
    for ax in axes:
        ax.set_ylim(0, 1.05); comma(ax); mark_events(ax)
    axes[1].legend(frameon=True, fontsize=9, loc="lower left")
    fig.autofmt_xdate()
    save(fig, "exp2_stability")

    meta = pd.DataFrame([{"k_base": k, "k_after_e3": k_e3,
                          "restart_dates": ", ".join(str(d.date()) for d in restarts),
                          "tree_accuracy": acc}])
    save_table(meta, "exp2_meta")
    print(sm.round(3).to_string()); print(gtr.round(3).to_string())
    print(pd.DataFrame(exp_rows).round(3).to_string()); print(meta.to_string())


if __name__ == "__main__":
    main()
