"""Phase 4: statistical inference.

One idea behind every test: "Is the average of some per-event number equal to the value we
would expect if the Fed had no effect?"

    mean CAR      vs 0                      -> consistent direction (in percent)
    mean SCAR     vs 0                      -> consistent direction (in noise units; BMP 1991 logic)
    mean SCAR^2   vs E[SCAR^2 | no effect]  -> D1: bigger moves than normal, either direction
    mean |SCAR|   vs E[|SCAR| | no effect]  -> D2: same, less driven by one extreme event

The standard error of the average uses Newey-West (HAC): robust to unequal noise across events
(heteroskedasticity) and to correlation between nearby events (autocorrelation).
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import gammaln

DEFAULT_LAGS = 3  # floor(4 * (87/100)^(2/9)) = 3, the Newey-West (1994) rule of thumb


# --------------------------------------------------------------------------------------------
# Standard errors of a mean
# --------------------------------------------------------------------------------------------

def naive_se(x: np.ndarray) -> float:
    """Classic SE of a mean: SD / sqrt(N). Assumes independent, equally noisy observations."""
    x = np.asarray(x, dtype=float)
    return x.std(ddof=1) / np.sqrt(x.size)


def newey_west_se(x: np.ndarray, lags: int = DEFAULT_LAGS) -> float:
    """Newey-West (HAC) standard error of the mean of x (x must be in time order).

    Step 1  deviations u_t = x_t - mean(x)
    Step 2  autocovariances gamma_k = (1/N) * sum_t u_t * u_{t-k},  k = 0..lags
    Step 3  long-run variance S = gamma_0 + 2 * sum_k w_k * gamma_k,  Bartlett weights
            w_k = 1 - k/(lags+1): near neighbours count more, far ones less (keeps S >= 0)
    Step 4  Var(mean) = S / N, times the small-sample correction N/(N-1)
            (with lags=0 this reproduces the naive SE exactly)
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    u = x - x.mean()
    s = (u @ u) / n
    for k in range(1, lags + 1):
        gamma_k = (u[k:] @ u[:-k]) / n
        s += 2 * (1 - k / (lags + 1)) * gamma_k
    return float(np.sqrt(s / n * n / (n - 1)))


# --------------------------------------------------------------------------------------------
# The one test
# --------------------------------------------------------------------------------------------

def mean_test(x: np.ndarray, benchmark=0.0, lags: int = DEFAULT_LAGS,
              alternative: str = "two-sided", level: float = 0.95) -> dict:
    """Test H0: mean(x - benchmark) = 0 with a Newey-West SE and a t(N-1) reference distribution.

    benchmark may be a scalar or a per-event array (e.g. each event's expected SCAR^2).
    alternative: "two-sided" (H1: != 0) or "greater" (H1: > 0).
    Returns the estimate, both SEs, t, df, p-value and a two-sided confidence interval
    for the mean difference.
    """
    x = np.asarray(x, dtype=float)
    d = x - np.asarray(benchmark, dtype=float)
    n = d.size
    est = d.mean()
    se = newey_west_se(d, lags) if lags is not None else naive_se(d)
    t = est / se
    df = n - 1
    if alternative == "two-sided":
        p = 2 * stats.t.sf(abs(t), df)
    elif alternative == "greater":
        p = stats.t.sf(t, df)
    else:
        raise ValueError("alternative must be 'two-sided' or 'greater'")
    q = stats.t.ppf(0.5 + level / 2, df)
    return {
        "n": n, "mean_x": x.mean(), "mean_benchmark": float(np.mean(benchmark)),
        "estimate": est, "se_naive": naive_se(d), "se": se, "lags": lags,
        "t": t, "df": df, "p": p, "alternative": alternative,
        "ci_low": est - q * se, "ci_high": est + q * se,
    }


# --------------------------------------------------------------------------------------------
# What a SCAR looks like when there is NO effect
# --------------------------------------------------------------------------------------------
# Under no effect (and the normal-return model), SCAR = CAR / estimated sd(CAR) follows a
# t-distribution with nu degrees of freedom: nu = n_est - 1 (constant-mean model, one fitted
# parameter) or n_est - 2 (market model, two fitted parameters).

def expected_scar_sq(nu: np.ndarray) -> np.ndarray:
    """E[SCAR^2] = Var(t_nu) = nu / (nu - 2)   (about 1.01 for nu ~ 200)."""
    nu = np.asarray(nu, dtype=float)
    return nu / (nu - 2)


def expected_abs_scar(nu: np.ndarray) -> np.ndarray:
    """E|SCAR| = E|t_nu| = 2 sqrt(nu) Gamma((nu+1)/2) / (sqrt(pi) (nu-1) Gamma(nu/2))
    (about 0.80; tends to sqrt(2/pi) = 0.798 for large nu)."""
    nu = np.asarray(nu, dtype=float)
    log_ratio = gammaln((nu + 1) / 2) - gammaln(nu / 2)
    return 2 * np.sqrt(nu) * np.exp(log_ratio) / (np.sqrt(np.pi) * (nu - 1))


# --------------------------------------------------------------------------------------------
# Phase 5: regression with Newey-West standard errors (for differences between regimes)
# --------------------------------------------------------------------------------------------

def hac_regression(y: np.ndarray, X: np.ndarray, lags: int | None = DEFAULT_LAGS) -> dict:
    """OLS of y on X with Newey-West (HAC) standard errors, written out step by step.

    Step 1  b = (X'X)^-1 X'y and residuals u = y - Xb
    Step 2  g_t = x_t * u_t  (each observation's contribution to the estimating equations)
    Step 3  S = sum_t g_t g_t' + sum_{k=1..lags} w_k * sum_t (g_t g_{t-k}' + g_{t-k} g_t'),
            Bartlett weights w_k = 1 - k/(lags+1)
    Step 4  Var(b) = (X'X)^-1 S (X'X)^-1 * n/(n-K)   ("sandwich", small-sample corrected)
    lags=None gives classic OLS SEs (equal noise, independence).
    Rows of y and X must be in time order.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, K = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    u = y - X @ b
    if lags is None:
        V = (u @ u) / (n - K) * xtx_inv
    else:
        g = X * u[:, None]
        S = g.T @ g
        for k in range(1, lags + 1):
            G = g[k:].T @ g[:-k]
            S += (1 - k / (lags + 1)) * (G + G.T)
        V = xtx_inv @ S @ xtx_inv * n / (n - K)
    return {"params": b, "se": np.sqrt(np.diag(V)), "df": n - K, "n": n}


def difference_test(y: np.ndarray, high: np.ndarray, lags: int | None = DEFAULT_LAGS,
                    level: float = 0.95, power: float = 0.80) -> dict:
    """Difference in means (high - low) via the regression y = a + b*High + e, Newey-West SEs.

    a = mean of the low group; b = mean(high) - mean(low).
    Also returns the minimum detectable difference (MDD): the true |difference| that a
    two-sided 5% test would detect with 80% probability, = (t_0.975 + t_0.80) * SE (about 2.8 SE).
    """
    y = np.asarray(y, dtype=float)
    high = np.asarray(high, dtype=float)
    X = np.column_stack([np.ones_like(high), high])
    r = hac_regression(y, X, lags)
    b, se, df = r["params"][1], r["se"][1], r["df"]
    t = b / se
    q = stats.t.ppf(0.5 + level / 2, df)
    return {
        "n_high": int(high.sum()), "n_low": int((1 - high).sum()),
        "mean_high": y[high == 1].mean(), "mean_low": y[high == 0].mean(),
        "diff": b, "se": se, "t": t, "df": df, "p": 2 * stats.t.sf(abs(t), df),
        "ci_low": b - q * se, "ci_high": b + q * se,
        "mdd": (q + stats.t.ppf(power, df)) * se, "lags": lags,
    }
