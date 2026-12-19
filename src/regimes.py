"""Phase 5: classify each FOMC event into a high- or low-volatility regime using VIX.

Timing rule (no look-ahead): VIX is read at the close of day -2. The event window starts at
day -1, and same-day market returns and VIX changes are almost mirror images (correlation
-0.79 in our data). So VIX at day -1 or day 0 would already contain part of the outcome we
measure, and splitting on it would create a regime difference mechanically.

Rules (all use VIX information available at day -2 or earlier; none uses returns):
    median    PRIMARY. High if VIX(-2) > median of VIX(-2) across the baseline events.
    vix20     High if VIX(-2) > 20 (fixed market rule of thumb, independent of our sample).
    trailing  High if VIX(-2) > median VIX over the 252 trading days ending at day -2 (real-time).
    tercile   High = top third, low = bottom third of VIX(-2); middle third dropped (NaN).
    avg5      High if mean VIX over days -6..-2 > its median across events (smooths spikes).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VIX_OFFSET = -2           # day relative to day 0 at which VIX is measured
AVG_WINDOW = (-6, -2)     # for the 5-day-average rule
TRAILING_DAYS = 252       # for the real-time trailing-median rule
FIXED_THRESHOLD = 20.0

RULES = ["median", "vix20", "trailing", "tercile", "avg5"]


def align_vix(vix: pd.Series, calendar: pd.DatetimeIndex) -> np.ndarray:
    """VIX on the French trading calendar (Phase 1 confirmed no trading day lacks a VIX value)."""
    v = vix.reindex(calendar)
    if v.isna().any():
        raise ValueError(f"{int(v.isna().sum())} trading days have no VIX value")
    return v.to_numpy()


def vix_features(vix: np.ndarray, day0_pos: np.ndarray) -> pd.DataFrame:
    """Per event: VIX at day -2, its 5-day average (days -6..-2), and its trailing 1-year median.
    Every quantity ends at day -2, i.e. before the event window opens."""
    rows = []
    for p in np.asarray(day0_pos):
        end = p + VIX_OFFSET
        if end - TRAILING_DAYS + 1 < 0:
            raise ValueError("Not enough VIX history for the trailing-median rule")
        rows.append({
            "vix_m2": vix[end],
            "vix_avg5": vix[p + AVG_WINDOW[0]: end + 1].mean(),
            "vix_trailing_median": np.median(vix[end - TRAILING_DAYS + 1: end + 1]),
        })
    return pd.DataFrame(rows)


def classify(features: pd.DataFrame) -> pd.DataFrame:
    """Return a 0/1 'high' indicator per rule (tercile uses NaN for the dropped middle third).
    At-the-threshold values count as LOW, so with 87 events the median split is 43 high / 44 low."""
    f = features
    out = pd.DataFrame(index=f.index)
    out["high_median"] = (f.vix_m2 > f.vix_m2.median()).astype(int)
    out["high_vix20"] = (f.vix_m2 > FIXED_THRESHOLD).astype(int)
    out["high_trailing"] = (f.vix_m2 > f.vix_trailing_median).astype(int)
    lo, hi = f.vix_m2.quantile([1 / 3, 2 / 3])
    out["high_tercile"] = np.where(f.vix_m2 > hi, 1.0, np.where(f.vix_m2 <= lo, 0.0, np.nan))
    out["high_avg5"] = (f.vix_avg5 > f.vix_avg5.median()).astype(int)
    return out
