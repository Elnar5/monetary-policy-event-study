"""Data collection and loading for the FOMC event study.

Sources
-------
* Kenneth R. French Data Library (Tuck School of Business, Dartmouth):
    - "F-F_Research_Data_Factors_daily"  -> Mkt-RF, SMB, HML, RF (daily, in PERCENT)
    - "12_Industry_Portfolios_Daily"     -> 12 industry portfolio returns (daily, in PERCENT);
      we keep table 0 = value-weighted returns.
* FRED (Federal Reserve Bank of St. Louis): series VIXCLS = CBOE VIX daily close (index points).
  Last-resort fallback: Cboe's own VIX history file (the original source of VIXCLS; identical
  closes, checked on 2026-12-19), put on FRED's weekday calendar so the saved file has the same layout.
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
EXT_START = "2010-07-01"  # Phase 6 extended sample: room for 2012 estimation windows

FF_FACTORS = "F-F_Research_Data_Factors_daily"
FF_INDUSTRIES = "12_Industry_Portfolios_Daily"
FRED_VIX = "VIXCLS"

FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
CBOE_VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"


def _manual_fallback(what: str, url: str, target: Path) -> str:
    return (
        f"Could not download {what} automatically.\n"
        f"Manual fallback: download {url}\n"
        f"and save it as {target} (see data/README.md for the expected format)."
    )


def download_french(name: str, start: str = START, end: str = END, suffix: str = "") -> pd.DataFrame:
    """Download table 0 of a Kenneth French daily dataset and save it to data/<name><suffix>.csv.

    Values are left exactly as published (percent per day, e.g. 0.52 means +0.52%).
    suffix="_ext" is used for the Phase 6 extended sample, so the main files are never overwritten
    (the French library revises history between vintages).
    """
    import pandas_datareader.data as web

    target = DATA_DIR / f"{name}{suffix}.csv"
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


def _download_fred_csv(series: str, start: str, end: str) -> pd.DataFrame:
    """Read a FRED series from its public CSV link. Missing values ('.' or empty) become NaN."""
    import io

    import requests

    url = FRED_URL.format(series=series) + f"&cosd={start}&coed={end}"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (research script)"}, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), na_values=["."], index_col=0, parse_dates=True)
    df.columns = [series]
    return df.loc[start:end]


def _download_cboe_vix(start: str, end: str) -> pd.DataFrame:
    """Read the VIX daily close from Cboe's own history file, in FRED's VIXCLS layout.

    Cboe publishes only trading days (DATE in MM/DD/YYYY, CLOSE in index points). FRED lists every
    weekday and leaves market holidays empty, so the closes are placed on the weekday calendar and
    holidays become NaN. The result has the same rows, column name and values as FRED's file
    (verified 2026-12-19: identical on every day of 2010-07-01..2025-12-31, holidays included).
    """
    import io

    import requests

    resp = requests.get(CBOE_VIX_URL, headers={"User-Agent": "Mozilla/5.0 (research script)"}, timeout=60)
    resp.raise_for_status()
    raw = pd.read_csv(io.StringIO(resp.text))
    close = pd.Series(raw["CLOSE"].to_numpy(dtype=float),
                      index=pd.to_datetime(raw["DATE"], format="%m/%d/%Y"))
    weekdays = pd.bdate_range(start, end)
    # Guard: the file must cover the whole requested range, otherwise missing days would
    # silently look like holidays.
    if close.index.min() > weekdays[0] + pd.Timedelta(days=7) or close.index.max() < weekdays[-1] - pd.Timedelta(days=7):
        raise ValueError(f"Cboe VIX history covers {close.index.min().date()}..{close.index.max().date()}, "
                         f"not the requested {start}..{end}")
    return close.reindex(weekdays).to_frame(FRED_VIX)


def download_vix(start: str = START, end: str = END, suffix: str = "") -> pd.DataFrame:
    """Download the VIX daily close and save it to data/VIXCLS<suffix>.csv. Market holidays appear as NaN.

    Routes, in order (each tried only if the previous one fails):
      1. FRED VIXCLS via pandas-datareader;
      2. FRED's direct CSV link (pandas-datareader's request is sometimes refused);
      3. Cboe's own VIX history file (FRED sometimes refuses all automated requests).
    All three give the same values; the route used is printed.
    """
    import pandas_datareader.data as web

    target = DATA_DIR / f"{FRED_VIX}{suffix}.csv"
    routes = [
        ("FRED via pandas-datareader", lambda: web.DataReader(FRED_VIX, "fred", start=start, end=end)),
        ("FRED direct CSV", lambda: _download_fred_csv(FRED_VIX, start, end)),
        ("Cboe VIX_History.csv", lambda: _download_cboe_vix(start, end)),
    ]
    errors = []
    for label, fetch in routes:
        try:
            df = fetch()
            break
        except Exception as exc:  # network refusal / parsing problem -> try the next route
            errors.append(f"{label}: {type(exc).__name__}: {str(exc).splitlines()[0][:150]}")
    else:
        raise RuntimeError(_manual_fallback("VIX (FRED VIXCLS)", FRED_URL.format(series=FRED_VIX), target)
                           + "\nRoutes tried:\n  " + "\n  ".join(errors))
    for e in errors:
        print(f"VIX route failed -> {e}")
    print(f"VIX source used: {label}")
    df.index.name = "date"
    df.to_csv(target)
    return df


# ---------------------------------------------------------------------------
# Loaders: read the saved raw files (used by all later phases)
# ---------------------------------------------------------------------------

def load_csv(name: str) -> pd.DataFrame:
    """Load a saved raw file from data/ with a DatetimeIndex."""
    return pd.read_csv(DATA_DIR / f"{name}.csv", index_col="date", parse_dates=["date"])


def load_fomc_dates(baseline_only: bool = False, include_extended: bool = False) -> pd.DataFrame:
    """Load the curated FOMC decision dates.

    baseline_only=True keeps only the scheduled meetings used in the main analysis
    (unscheduled emergency decisions are excluded because their timing is endogenous).
    include_extended=False (default) drops the 2010-2013 rows (types ending in '_ext') that
    exist only for the Phase 6 extended-sample robustness check, so the main analysis is
    unaffected by them.
    """
    df = pd.read_csv(DATA_DIR / "fomc_dates.csv", parse_dates=["decision_date"])
    if not include_extended:
        df = df[~df["type"].str.endswith("_ext")]
    if baseline_only:
        df = df[df["in_baseline"] == 1]
    return df.reset_index(drop=True)
