"""Phase 6: VIX-matched placebo studies and the difference-in-differences (DiD).

Idea: build many versions of "our study, but on ordinary days without the Fed". Each FOMC event
gets a pool of look-alike non-FOMC days (similar VIX at day -2, within +/-6 months); a placebo
study draws one look-alike per event and computes exactly the same statistics. The spread of
those statistics across placebo studies is the null distribution, taken from real market data
(fat tails, volatility clustering, stale sigma_hat included) instead of from a t-distribution.

    DiD = (FOMC high - FOMC low) - average over placebo studies of (placebo high - placebo low)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.inference import DEFAULT_LAGS, difference_test, hac_regression, mean_test

MIN_GAP = 6          # placebo days are >= 6 trading days from every FOMC decision (excludes +/-5)
MATCH_K = 10         # pool size: the K days closest in VIX(-2)
MATCH_RADIUS = 126   # within +/- 126 trading days (~6 months) of the event
N_STUDIES = 2000
SEED = 20260319


def eligible_positions(n_days: int, fomc_pos: np.ndarray, first: int, last: int,
                       min_gap: int = MIN_GAP) -> np.ndarray:
    """Trading-day positions in [first, last] at least `min_gap` days from every FOMC day 0."""
    cand = np.arange(first, last + 1)
    dist = np.abs(cand[:, None] - np.asarray(fomc_pos)[None, :]).min(axis=1)
    return cand[dist >= min_gap]


def match_pools(event_pos: np.ndarray, event_vix: np.ndarray, elig_pos: np.ndarray, elig_vix: np.ndarray,
                k: int = MATCH_K, radius: int = MATCH_RADIUS) -> tuple[list[np.ndarray], pd.DataFrame]:
    """For each event: indices (into the eligible arrays) of the k days closest in VIX(-2)
    within +/- radius trading days. Raises if any event has fewer than k candidates."""
    pools, rows = [], []
    for p, v in zip(event_pos, event_vix):
        near = np.flatnonzero(np.abs(elig_pos - p) <= radius)
        if near.size < k:
            raise ValueError(f"Only {near.size} placebo candidates near position {p}")
        gap = np.abs(elig_vix[near] - v)
        chosen = near[np.argsort(gap, kind="stable")[:k]]
        pools.append(chosen)
        rows.append({"n_candidates": near.size, "mean_abs_vix_gap": np.abs(elig_vix[chosen] - v).mean(),
                     "max_abs_vix_gap": np.abs(elig_vix[chosen] - v).max()})
    return pools, pd.DataFrame(rows)


def draw_studies(pools: list[np.ndarray], n_studies: int = N_STUDIES, seed: int = SEED) -> np.ndarray:
    """(n_studies x n_events) indices: one look-alike per event, avoiding re-using the same day
    within a study when possible (neighbouring events' pools can overlap)."""
    rng = np.random.default_rng(seed)
    n_ev = len(pools)
    out = np.empty((n_studies, n_ev), dtype=int)
    for s in range(n_studies):
        used = set()
        for i in rng.permutation(n_ev):
            free = [c for c in pools[i] if c not in used]
            pick = rng.choice(free if free else pools[i])
            out[s, i] = pick
            used.add(int(pick))
    return out


def study_statistics(car, scar, d1, labels: dict, vix_m2: np.ndarray) -> dict:
    """All Phase 4/5 statistics for one study (rows in event time order), plus the analytic
    p-values, so we can also measure how often our t-tests 'reject' on placebo studies."""
    st = {"mean CAR": car.mean(), "mean SCAR": scar.mean(), "D1 (pooled)": d1.mean()}
    for col, x in [("CAR", car), ("SCAR", scar), ("D1", d1)]:
        st[f"diff {col} (median)"] = x[labels["median"] == 1].mean() - x[labels["median"] == 0].mean()
    for rule in ["trailing", "avg5"]:
        h = labels[rule]
        st[f"diff D1 ({rule})"] = d1[h == 1].mean() - d1[h == 0].mean()
    X = np.column_stack([np.ones_like(vix_m2), vix_m2 / 10])
    st["D1 slope per +10 VIX"] = float(np.linalg.lstsq(X, d1, rcond=None)[0][1])
    st["p: mean CAR"] = mean_test(car, 0.0, DEFAULT_LAGS)["p"]
    st["p: D1 (pooled)"] = mean_test(d1, 0.0, DEFAULT_LAGS, "greater")["p"]
    for col, x in [("CAR", car), ("SCAR", scar), ("D1", d1)]:
        st[f"p: diff {col} (median)"] = difference_test(x, labels["median"])["p"]
    return st


def did_summary(fomc: dict, placebo: pd.DataFrame, stats: list[str]) -> pd.DataFrame:
    """FOMC value vs the placebo distribution: DiD, approx 95% CI, and two-sided placebo p-value
    (share of placebo studies at least as far from the placebo mean as the FOMC value)."""
    rows = []
    for s in stats:
        pv = placebo[s].to_numpy()
        mu, sd = pv.mean(), pv.std(ddof=1)
        did = fomc[s] - mu
        rows.append({"statistic": s, "fomc": fomc[s], "placebo_mean": mu, "placebo_sd": sd,
                     "did": did, "ci_low": did - 1.96 * sd, "ci_high": did + 1.96 * sd,
                     "placebo_p": float(np.mean(np.abs(pv - mu) >= abs(did))),
                     "n_studies": len(pv)})
    return pd.DataFrame(rows)
