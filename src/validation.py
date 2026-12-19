"""Phase 3 checks: prove the abnormal-return code does what the statistics say it should.

Each check returns (passed: bool, message: str). scripts/03_abnormal_returns.py runs them all
and stops if any fails, so a bug can never silently reach the results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.abnormal import (
    car_variance_constant_mean, car_variance_market_model, fit_constant_mean, fit_market_model,
)

SEED = 20151216  # fixed seed so the simulated checks are reproducible


def check_known_answer() -> tuple[bool, str]:
    """Simulate data with KNOWN alpha=0.01, beta=1.3 and check they are recovered.

    (a) No noise: estimates must be exact (to floating-point precision).
    (b) With noise and a large sample: estimates must be within a tight tolerance.
    """
    rng = np.random.default_rng(SEED)
    x = rng.normal(0.05, 1.1, 200)
    exact = fit_market_model(0.01 + 1.3 * x, x)
    ok_a = abs(exact["alpha"] - 0.01) < 1e-12 and abs(exact["beta"] - 1.3) < 1e-12

    x = rng.normal(0.05, 1.1, 200_000)
    y = 0.01 + 1.3 * x + rng.normal(0, 0.5, x.size)
    est = fit_market_model(y, x)
    ok_b = abs(est["alpha"] - 0.01) < 0.01 and abs(est["beta"] - 1.3) < 0.01 \
        and abs(est["sigma_eps"] - 0.5) < 0.01
    msg = (f"noise-free: alpha={exact['alpha']:.6f}, beta={exact['beta']:.6f}; "
           f"noisy n=200k: alpha={est['alpha']:.4f}, beta={est['beta']:.4f}, sigma={est['sigma_eps']:.4f}")
    return ok_a and ok_b, msg


def check_variance_formulas(n_sims: int = 20_000) -> tuple[bool, str]:
    """Simulate many events with NO effect; the SCARs should then have standard deviation ~1.

    This checks the Var(CAR) formulas (including the estimation-error terms) by brute force.
    With sigma estimated from ~200 days, SCAR follows roughly a t-distribution: SD ~ 1.005.
    """
    rng = np.random.default_rng(SEED + 1)
    n, L = 200, 3
    scar_a, scar_b = [], []
    for _ in range(n_sims):
        r = rng.normal(0.05, 1.1, n + L)
        fit = fit_constant_mean(r[:n])
        car = (r[n:] - fit["mu"]).sum()
        scar_a.append(car / np.sqrt(car_variance_constant_mean(fit["sigma"], n, L)))

        x = rng.normal(0.05, 1.1, n + L)
        y = 0.01 + 1.3 * x + rng.normal(0, 0.5, n + L)
        mm = fit_market_model(y[:n], x[:n])
        car = (y[n:] - mm["alpha"] - mm["beta"] * x[n:]).sum()
        scar_b.append(car / np.sqrt(car_variance_market_model(mm["sigma_eps"], mm["xtx_inv"], x[n:])))
    sd_a, sd_b = np.std(scar_a), np.std(scar_b)
    ok = abs(sd_a - 1) < 0.03 and abs(sd_b - 1) < 0.03
    return ok, f"SD of simulated null SCARs: constant-mean {sd_a:.3f}, market model {sd_b:.3f} (target ~1.00)"


def check_against_statsmodels(y: np.ndarray, x: np.ndarray, x_event: np.ndarray,
                              tol: float = 1e-8) -> tuple[bool, float]:
    """Compare the closed-form OLS with statsmodels OLS on one real regression.

    Compares alpha, beta, sigma_eps, R^2, and the one-day prediction-error variance
    (statsmodels' se_obs^2 must equal car_variance_market_model for a single day).
    Returns (passed, largest absolute difference).
    """
    mine = fit_market_model(y, x)
    res = sm.OLS(y, sm.add_constant(x)).fit()
    pred = res.get_prediction(sm.add_constant(x_event, has_constant="add")).summary_frame()
    my_var1 = np.array([car_variance_market_model(mine["sigma_eps"], mine["xtx_inv"], x_event[[i]])
                        for i in range(x_event.size)])
    diffs = [
        abs(mine["alpha"] - res.params[0]), abs(mine["beta"] - res.params[1]),
        abs(mine["sigma_eps"] - np.sqrt(res.scale)), abs(mine["r2"] - res.rsquared),
        # one-day prediction-error variance = sigma^2 + Var(predicted mean)
        np.max(np.abs(my_var1 - (res.scale + pred["mean_se"].to_numpy() ** 2))),
    ]
    worst = float(max(diffs))
    return worst < tol, worst


def check_estimation_residuals_mean_zero(resid_means: pd.Series, tol: float = 1e-10) -> tuple[bool, str]:
    """By construction (mu_hat and alpha_hat are fitted means), estimation-window ARs average 0."""
    worst = float(resid_means.abs().max())
    return worst < tol, f"largest |mean estimation-window AR| = {worst:.2e} over {len(resid_means)} fits"
