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


# ============================================================================================
# Phase 4 checks
# ============================================================================================

def check_newey_west_vs_statsmodels(series: list[np.ndarray], max_lag: int = 6,
                                    tol: float = 1e-10) -> tuple[bool, str]:
    """Hand-coded Newey-West SE must equal statsmodels' HAC SE (OLS on a constant,
    Bartlett kernel, small-sample correction) for every series and lags 0..max_lag."""
    from src.inference import newey_west_se
    worst = 0.0
    for x in series:
        X = np.ones((len(x), 1))
        for L in range(max_lag + 1):
            sm_se = sm.OLS(x, X).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": True}).bse[0]
            worst = max(worst, abs(newey_west_se(x, L) - sm_se))
    return worst < tol, f"largest abs difference = {worst:.2e} ({len(series)} series x lags 0..{max_lag})"


def check_expected_scar_moments() -> tuple[bool, str]:
    """Closed-form E[SCAR^2] and E|SCAR| under no effect vs (a) large-nu limits, (b) simulation."""
    from src.inference import expected_abs_scar, expected_scar_sq
    rng = np.random.default_rng(SEED + 2)
    nu = 199
    draws = rng.standard_t(nu, 2_000_000)
    e2, e1 = float(expected_scar_sq(nu)), float(expected_abs_scar(nu))
    ok = (abs(float(expected_abs_scar(1e7)) - np.sqrt(2 / np.pi)) < 1e-5
          and abs(np.mean(draws ** 2) - e2) < 0.005 and abs(np.mean(np.abs(draws)) - e1) < 0.002)
    return ok, (f"nu=199: E[SCAR^2]={e2:.4f} (sim {np.mean(draws**2):.4f}), "
                f"E|SCAR|={e1:.4f} (sim {np.mean(np.abs(draws)):.4f})")


def simulate_rejection_rates(n_reps: int = 2000, n_events: int = 87, n_est: int = 200, L: int = 3,
                             mean_effect: float = 0.0, vol_mult: float = 1.0, fat_tails: bool = False,
                             alpha: float = 0.05, seed: int = SEED + 3) -> dict:
    """Simulate whole studies (87 events each) and count how often each Phase 4 test rejects.

    mean_effect: true CAR added to every event (percent); vol_mult: event-window volatility
    multiplier (1 = FOMC days as noisy as normal days). With mean_effect=0 and vol_mult=1 the
    rejection rate is the test's SIZE (should be ~5%); otherwise it is its POWER.
    fat_tails=True draws returns from a scaled t(4) instead of a normal (stress test).
    """
    from src.inference import expected_abs_scar, expected_scar_sq, mean_test
    rng = np.random.default_rng(seed)
    mu0, sd0 = 0.05, 1.1
    nu = n_est - 1
    e2, e1 = float(expected_scar_sq(nu)), float(expected_abs_scar(nu))
    rej = {"mean CAR": 0, "mean SCAR": 0, "D1 SCAR^2": 0, "D2 |SCAR|": 0}
    for _ in range(n_reps):
        if fat_tails:
            z = rng.standard_t(4, (n_events, n_est + L)) / np.sqrt(2.0)  # t(4) has variance 2
        else:
            z = rng.standard_normal((n_events, n_est + L))
        z[:, n_est:] *= vol_mult
        r = mu0 + sd0 * z
        r[:, n_est:] += mean_effect / L
        mu = r[:, :n_est].mean(axis=1)
        sigma = r[:, :n_est].std(axis=1, ddof=1)
        car = (r[:, n_est:] - mu[:, None]).sum(axis=1)
        scar = car / (sigma * np.sqrt(L + L ** 2 / n_est))
        rej["mean CAR"] += mean_test(car)["p"] < alpha
        rej["mean SCAR"] += mean_test(scar)["p"] < alpha
        rej["D1 SCAR^2"] += mean_test(scar ** 2, e2, alternative="greater")["p"] < alpha
        rej["D2 |SCAR|"] += mean_test(np.abs(scar), e1, alternative="greater")["p"] < alpha
    return {k: v / n_reps for k, v in rej.items()}


# ============================================================================================
# Phase 5 checks
# ============================================================================================

def check_hac_regression_vs_statsmodels(cases: list[tuple[np.ndarray, np.ndarray]],
                                        max_lag: int = 6, tol: float = 1e-10) -> tuple[bool, str]:
    """Hand-coded regression Newey-West (and classic OLS) SEs must equal statsmodels'."""
    from src.inference import hac_regression
    worst = 0.0
    for y, X in cases:
        ref = sm.OLS(y, X).fit()
        worst = max(worst, np.max(np.abs(hac_regression(y, X, None)["se"] - ref.bse)),
                    np.max(np.abs(hac_regression(y, X, None)["params"] - ref.params)))
        for L in range(max_lag + 1):
            sm_se = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": True}).bse
            worst = max(worst, np.max(np.abs(hac_regression(y, X, L)["se"] - sm_se)))
    return worst < tol, f"largest abs difference = {worst:.2e} ({len(cases)} regressions x classic + lags 0..{max_lag})"


def check_dummy_equals_difference(y: np.ndarray, high: np.ndarray) -> tuple[bool, str]:
    """The dummy coefficient must equal mean(high) - mean(low) exactly (pure algebra)."""
    from src.inference import difference_test
    r = difference_test(y, high)
    direct = y[high == 1].mean() - y[high == 0].mean()
    return abs(r["diff"] - direct) < 1e-12, f"dummy coefficient {r['diff']:.6f} vs direct difference {direct:.6f}"


def simulate_regime_tests(sd_low: float, sd_high: float, n_reps: int = 2000, n_events: int = 87,
                          true_diff: float = 0.0, persistence: float = 0.8, nu: int = 199,
                          alpha: float = 0.05, seed: int = SEED + 4) -> dict:
    """Simulated studies that mimic the real complications:
    * regimes cluster in time: a latent 'VIX' follows an AR(1) with the given persistence and
      the median split defines High (so high-VIX events bunch together, as in 2020 and 2022);
    * high-VIX CARs are noisier (sd_high vs sd_low, calibrated on the real data).
    Returns rejection rates of the three regime tests. true_diff=0 gives SIZE, else POWER (CAR)."""
    from src.inference import difference_test, expected_scar_sq
    rng = np.random.default_rng(seed)
    e2 = float(expected_scar_sq(nu))
    rej = {"diff mean CAR": 0, "diff mean SCAR": 0, "diff D1": 0}
    for _ in range(n_reps):
        z = np.empty(n_events)
        z[0] = rng.standard_normal()
        for t in range(1, n_events):
            z[t] = persistence * z[t - 1] + np.sqrt(1 - persistence ** 2) * rng.standard_normal()
        high = (z > np.median(z)).astype(float)
        car = np.where(high == 1, sd_high, sd_low) * rng.standard_normal(n_events) + true_diff * high
        scar = rng.standard_t(nu, n_events)
        rej["diff mean CAR"] += difference_test(car, high)["p"] < alpha
        rej["diff mean SCAR"] += difference_test(scar, high)["p"] < alpha
        rej["diff D1"] += difference_test(scar ** 2 - e2, high)["p"] < alpha
    return {k: v / n_reps for k, v in rej.items()}
