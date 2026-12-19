"""Phase 6: one generic per-day pipeline for the market (Option A), reused by
placebo days, alternative windows, the zero-mean model, COVID variants and the extended sample.

Because every variant and every placebo day goes through `market_event_stats`, which calls the
same Phase 2/3/4 functions as the main analysis, "the same pipeline" is literally true.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.abnormal import (
    abnormal_constant_mean, car_variance_constant_mean, cumulative, fit_constant_mean, standardize,
)
from src.design import EVENT_WINDOW, estimation_positions, window_positions
from src.inference import DEFAULT_LAGS, difference_test, expected_scar_sq, mean_test


def market_event_stats(r: np.ndarray, calendar: pd.DatetimeIndex, day0_pos, exclusions: dict,
                       event_window: tuple[int, int] = EVENT_WINDOW, zero_mean: bool = False,
                       drop_est_dates: tuple[str, str] | None = None) -> pd.DataFrame:
    """Constant-mean (or zero-mean) CAR, SCAR and D1 for each day 0 position.

    zero_mean=True : AR = r (no mu subtracted); Var(CAR) = sigma^2 * L (no mean estimated).
    drop_est_dates : (start, end) dates removed from every estimation window (COVID variant).
    D1 = SCAR^2 - E[SCAR^2 | no effect], E = nu/(nu-2), nu = n_est - 1.
    """
    L = event_window[1] - event_window[0] + 1
    rows = []
    for p in np.asarray(day0_pos):
        est, _ = estimation_positions(int(p), exclusions)
        if drop_est_dates is not None:
            d = calendar[est]
            est = est[~((d >= pd.Timestamp(drop_est_dates[0])) & (d <= pd.Timestamp(drop_est_dates[1])))]
        fit = fit_constant_mean(r[est])
        evw = window_positions(int(p), event_window)
        if zero_mean:
            car = cumulative(r[evw])
            var = fit["sigma"] ** 2 * L
        else:
            car = cumulative(abnormal_constant_mean(r[evw], fit["mu"]))
            var = car_variance_constant_mean(fit["sigma"], fit["n"], L)
        scar = standardize(car, var)
        rows.append({"day0_pos": int(p), "n_est": fit["n"], "mu_hat": fit["mu"], "sigma_hat": fit["sigma"],
                     "car": car, "var_car": var, "scar": scar,
                     "d1": scar ** 2 - float(expected_scar_sq(fit["n"] - 1))})
    return pd.DataFrame(rows)


def primary_tests(df: pd.DataFrame, high_col: str = "high_median") -> list[dict]:
    """The pre-specified tests on one dataset (rows in time order):
    mean CAR (two-sided), D1 (one-sided), and the regime differences in CAR, SCAR and D1."""
    out = []
    m = mean_test(df["car"].to_numpy(), 0.0, DEFAULT_LAGS, "two-sided")
    out.append({"test": "mean CAR", "estimate": m["estimate"], "se": m["se"], "t": m["t"], "p": m["p"],
                "ci_low": m["ci_low"], "ci_high": m["ci_high"], "n": m["n"]})
    m = mean_test(df["d1"].to_numpy(), 0.0, DEFAULT_LAGS, "greater")
    out.append({"test": "D1 (pooled)", "estimate": m["estimate"], "se": m["se"], "t": m["t"], "p": m["p"],
                "ci_low": m["ci_low"], "ci_high": m["ci_high"], "n": m["n"]})
    for name, col in [("diff mean CAR", "car"), ("diff mean SCAR", "scar"), ("diff D1", "d1")]:
        d = difference_test(df[col].to_numpy(), df[high_col].to_numpy())
        out.append({"test": name, "estimate": d["diff"], "se": d["se"], "t": d["t"], "p": d["p"],
                    "ci_low": d["ci_low"], "ci_high": d["ci_high"], "n": d["n_high"] + d["n_low"],
                    "n_high": d["n_high"], "mdd": d["mdd"]})
    return out


def market_daily_ar(r: np.ndarray, day0_pos, exclusions: dict, days: tuple[int, int] = (-5, 5)) -> np.ndarray:
    """Daily constant-mean ARs for days days[0]..days[1] around each event (rows = events).

    Uses exactly the same estimation windows and mu_hat as the main analysis; days outside
    [-1, +1] are DESCRIPTIVE context for Figure 1 only (no test is run on them).
    """
    rel = np.arange(days[0], days[1] + 1)
    out = np.empty((len(day0_pos), rel.size))
    for i, p in enumerate(np.asarray(day0_pos)):
        est, _ = estimation_positions(int(p), exclusions)
        mu = fit_constant_mean(r[est])["mu"]
        out[i] = abnormal_constant_mean(r[int(p) + rel], mu)
    return out
