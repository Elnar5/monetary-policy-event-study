"""Data collection and loading for the FOMC event study.

Sources
-------
* Kenneth R. French Data Library (Tuck School of Business, Dartmouth):
    - "F-F_Research_Data_Factors_daily"  -> Mkt-RF, SMB, HML, RF (daily, in PERCENT)
    - "12_Industry_Portfolios_Daily"     -> 12 industry portfolio returns (daily, in PERCENT);
      we keep table 0 = value-weighted returns.
* FRED (Federal Reserve Bank of St. Louis): series VIXCLS = CBOE VIX daily close (index points).
* data/fomc_dates.csv: hand-curated FOMC decision dates (see data/README.md).

Every download function saves an untouched copy of what the source returned into data/,
so the analysis never depends on re-downloading. If an online source fails, the error
message names the exact file to download manually and where to put it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

START = "2013-01-01"  # ~2 years before the first event: room for a 250-day estimation window
END = "2025-12-31"

FF_FACTORS = "F-F_Research_Data_Factors_daily"
FF_INDUSTRIES = "12_Industry_Portfolios_Daily"
FRED_VIX = "VIXCLS"

FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def _manual_fallback(what: str, url: str, target: Path) -> str:
    return (
        f"Could not download {what} automatically.\n"
        f"Manual fallback: download {url}\n"
        f"and save it as {target} (see data/README.md for the expected format)."
    )


def download_french(name: str, start: str = START, end: str = END) -> pd.DataFrame:
    """Download table 0 of a Kenneth French daily dataset and save it to data/<name>.csv.

    Values are left exactly as published (percent per day, e.g. 0.52 means +0.52%).
    """
    import pandas_datareader.data as web

    target = DATA_DIR / f"{name}.csv"
    try:
        tables = web.DataReader(name, "famafrench", start=start, end=end)
    except Exception as exc:  # network / parsing problem -> explain the fallback
        raise RuntimeError(_manual_fallback(name, FRENCH_URL.format(name=name), target)) from exc
    df = tables[0].copy()
    # pandas-datareader returns a daily PeriodIndex; convert to ordinary dates
    df.index = df.index.to_timestamp() if isinstance(df.index, pd.PeriodIndex) else pd.to_datetime(df.index)
    df.index.name = "date"
    df.to_csv(target)
    return df


def download_vix(start: str = START, end: str = END) -> pd.DataFrame:
    """Download FRED VIXCLS and save it to data/VIXCLS.csv. Market holidays appear as NaN."""
    import pandas_datareader.data as web

    target = DATA_DIR / f"{FRED_VIX}.csv"
    try:
        df = web.DataReader(FRED_VIX, "fred", start=start, end=end)
    except Exception as exc:
        raise RuntimeError(_manual_fallback("VIX (FRED VIXCLS)", FRED_URL.format(series=FRED_VIX), target)) from exc
    df.index.name = "date"
    df.to_csv(target)
    return df


# ---------------------------------------------------------------------------
# Loaders: read the saved raw files (used by all later phases)
# ---------------------------------------------------------------------------

def load_csv(name: str) -> pd.DataFrame:
    """Load a saved raw file from data/ with a DatetimeIndex."""
    return pd.read_csv(DATA_DIR / f"{name}.csv", index_col="date", parse_dates=["date"])


def load_fomc_dates(baseline_only: bool = False) -> pd.DataFrame:
    """Load the curated FOMC decision dates.

    baseline_only=True keeps only the scheduled meetings used in the main analysis
    (unscheduled emergency decisions are excluded because their timing is endogenous).
    """
    df = pd.read_csv(DATA_DIR / "fomc_dates.csv", parse_dates=["decision_date"])
    if baseline_only:
        df = df[df["in_baseline"] == 1]
    return df.reset_index(drop=True)
