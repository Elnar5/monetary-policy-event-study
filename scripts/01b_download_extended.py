"""Phase 6: download the EXTENDED-sample data (from 2010-07-01) into separate *_ext.csv files.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\01b_download_extended.py

The main-analysis files (data/*.csv without suffix) are never touched, so the committed main
results stay reproducible even though the French library revises history between vintages.
Only the market factors and VIX are needed (the extension covers the market, Option A).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import EXT_START, FF_FACTORS, download_french, download_vix  # noqa: E402

if __name__ == "__main__":
    f = download_french(FF_FACTORS, start=EXT_START, suffix="_ext")
    v = download_vix(start=EXT_START, suffix="_ext")
    print(f"factors_ext: {len(f)} rows {f.index.min().date()} to {f.index.max().date()}, missing {int(f.isna().sum().sum())}")
    print(f"VIX_ext: {len(v)} rows {v.index.min().date()} to {v.index.max().date()}, NaN {int(v.isna().sum().sum())}")
