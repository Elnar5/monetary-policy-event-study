"""Phase 3: normal-return models, abnormal returns (AR), cumulative abnormal returns (CAR).

Core idea:  raw return = normal return (would have happened anyway) + abnormal return (the event).
We estimate the normal return on a clean ESTIMATION window and subtract it in the EVENT window:

    AR_t = actual_t - normal_t          CAR = sum of AR_t over the event window

Two normal-return models:

* Option A (main), constant-mean model on the market excess return r = Mkt-RF:
      normal_t = mu_hat                 (the average daily excess return in the estimation window)
* Option B (secondary), market model on an industry's excess return y = R_i - RF:
      normal_t = alpha_hat + beta_hat * x_t,  with x = Mkt-RF

Variances below are the variance of a CAR *if the event had no effect*. They include both the
ordinary day-to-day noise and the error from having ESTIMATED the normal-return model
(MacKinlay 1997, "Event Studies in Economics and Finance", JEL 35(1)). Phase 4 uses them.

All inputs are plain NumPy arrays in percent per day; each function does one statistical step.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------------------------
# Option A: constant-mean model
# --------------------------------------------------------------------------------------------

def fit_constant_mean(r: np.ndarray) -> dict:
    """Estimate the normal return as a constant.

    mu_hat    = (1/n) * sum(r_t)                       average daily return
    sigma_hat = sqrt( sum((r_t - mu_hat)^2) / (n-1) )  daily noise; n-1 because mu_hat was
                                                       estimated from the same days (Bessel)
    """
    r = np.asarray(r, dtype=float)
    n = r.size
    mu = r.mean()
    sigma = np.sqrt(((r - mu) ** 2).sum() / (n - 1))
    return {"n": n, "mu": mu, "sigma": sigma}


def abnormal_constant_mean(r_event: np.ndarray, mu: float) -> np.ndarray:
    """AR_t = r_t - mu_hat."""
    return np.asarray(r_event, dtype=float) - mu


def car_variance_constant_mean(sigma: float, n: int, L: int) -> float:
    """Var(CAR) under no effect = sigma^2 * (L + L^2 / n).

    L * sigma^2      : L days of ordinary noise
    L^2 * sigma^2 / n: mu_hat's estimation error, subtracted L times (so it counts L^2 times)
    """
    return sigma ** 2 * (L + L ** 2 / n)


# --------------------------------------------------------------------------------------------
# Option B: market model, estimated by ordinary least squares (OLS)
# --------------------------------------------------------------------------------------------

def fit_market_model(y: np.ndarray, x: np.ndarray) -> dict:
    """OLS fit of y = alpha + beta * x + e (closed form, written out on purpose).

    beta_hat      = Cov(x, y) / Var(x)        sensitivity to the market
    alpha_hat     = mean(y) - beta_hat*mean(x) return when the market is flat
    sigma_eps_hat = sqrt( SSR / (n-2) )       industry-specific noise; n-2 (two parameters)
    r2            = 1 - SSR / SST             share of daily variance explained by the market
    xtx_inv       = (X'X)^-1 with X = [1, x]  needed for the prediction-error variance
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = y.size
    xd, yd = x - x.mean(), y - y.mean()
    beta = (xd * yd).sum() / (xd ** 2).sum()
    alpha = y.mean() - beta * x.mean()
    resid = y - (alpha + beta * x)
    ssr = (resid ** 2).sum()
    X = np.column_stack([np.ones(n), x])
    return {
        "n": n,
        "alpha": alpha,
        "beta": beta,
        "sigma_eps": np.sqrt(ssr / (n - 2)),
        "r2": 1 - ssr / (yd ** 2).sum(),
        "xtx_inv": np.linalg.inv(X.T @ X),
    }


def abnormal_market_model(y_event: np.ndarray, x_event: np.ndarray,
                          alpha: float, beta: float) -> np.ndarray:
    """AR_t = y_t - (alpha_hat + beta_hat * x_t)."""
    return np.asarray(y_event, dtype=float) - (alpha + beta * np.asarray(x_event, dtype=float))


def car_variance_market_model(sigma_eps: float, xtx_inv: np.ndarray, x_event: np.ndarray) -> float:
    """Var(CAR) under no effect = sigma_eps^2 * ( L + 1' X* (X'X)^-1 X*' 1 ).

    X* = [1, x_t] for the event-window days. The second term is the error from having
    estimated alpha and beta; it grows when event-window market moves are far from typical
    (a small error in beta, multiplied by a large market move, gives a large prediction error).
    """
    x_event = np.asarray(x_event, dtype=float)
    Xs = np.column_stack([np.ones(x_event.size), x_event])
    s = Xs.sum(axis=0)  # = 1' X*
    return sigma_eps ** 2 * (x_event.size + s @ xtx_inv @ s)


# --------------------------------------------------------------------------------------------
# Shared
# --------------------------------------------------------------------------------------------

def cumulative(ar: np.ndarray) -> float:
    """CAR = sum of the abnormal returns over the event window."""
    return float(np.sum(ar))


def standardize(car: float, var_car: float) -> float:
    """SCAR = CAR / sd(CAR): the CAR in units of that event's own normal noise."""
    return car / np.sqrt(var_car)
