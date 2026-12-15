"""Phase 1: download raw data into data/ and run basic sanity checks.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\01_download_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (  # noqa: E402
    FF_FACTORS, FF_INDUSTRIES, download_french, download_vix, load_fomc_dates,
)


def describe(name, df):
    print(f"\n=== {name} ===")
    print(f"rows={len(df)}  first={df.index.min().date()}  last={df.index.max().date()}")
    print("columns:", list(df.columns))
    print("missing values per column:", df.isna().sum().to_dict())
    print(df.describe().T[["mean", "std", "min", "max"]].round(3))


def main():
    factors = download_french(FF_FACTORS)
    describe(FF_FACTORS, factors)

    industries = download_french(FF_INDUSTRIES)
    describe(FF_INDUSTRIES, industries)

    vix = download_vix()
    describe("VIXCLS", vix)

    fomc = load_fomc_dates()
    print(f"\n=== FOMC dates ===\n{fomc['type'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
