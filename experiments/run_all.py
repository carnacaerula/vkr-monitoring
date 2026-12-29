"""Запуск всех экспериментов главы 3 по порядку.

    python experiments/run_all.py            # эксперименты 1–3
    python experiments/run_all.py --db       # плюс эксперимент 4 (нужна PostgreSQL)
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
scripts = ["exp1_drift.py", "exp2_clustering.py", "exp3_control.py"]
if "--db" in sys.argv:
    scripts.append("exp4_db_performance.py")
for s in scripts:
    t0 = time.perf_counter()
    print(f"=== {s}")
    subprocess.run([sys.executable, str(HERE / s)], check=True, cwd=HERE)
    print(f"    {time.perf_counter() - t0:.0f} с")
