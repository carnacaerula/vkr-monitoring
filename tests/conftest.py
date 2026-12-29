import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def portfolio():
    from monitoring import data as dt
    return dt.load_snapshots(ROOT / "data" / "portfolio_snapshots.csv.gz")
