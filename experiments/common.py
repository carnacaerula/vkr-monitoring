"""Общие настройки экспериментов: пути, загрузка данных, оформление графиков."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import logging
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
BUILD = ROOT / "data_build"
RESULTS.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))

from monitoring import data as dt  # noqa: E402

EVENTS = {"E1": "2025-01-31", "E2": "2025-07-31", "E3": "2026-01-31"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load_main() -> pd.DataFrame:
    return dt.load_snapshots(DATA / "portfolio_snapshots.csv.gz")


def generate(name: str, **kwargs) -> pd.DataFrame:
    """Генерирует вариант данных (другое начальное состояние или сила события)."""
    out = BUILD / name
    snap = out / "portfolio_snapshots.parquet"
    if not snap.exists():
        args = [sys.executable, str(ROOT / "generator" / "generate_portfolio.py"), "--out", str(out)]
        for k, v in kwargs.items():
            args += [f"--{k.replace('_', '-')}", str(v)]
        subprocess.run(args, check=True, capture_output=True)
    return dt.load_snapshots(snap)


def mark_events(ax, events=("E1", "E2", "E3")):
    for e in events:
        d = pd.Timestamp(EVENTS[e])
        ax.axvline(d, color="0.4", ls="--", lw=0.8)
        ax.text(d, ax.get_ylim()[1], f" {e}", va="top", ha="left", fontsize=9, color="0.3")


def comma(ax, axis="y", digits=2):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.{digits}f}".replace(".", ","))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save(fig, name: str):
    fig.savefig(RESULTS / f"{name}.png")
    plt.close(fig)


def save_table(df: pd.DataFrame, name: str):
    df.to_csv(RESULTS / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
