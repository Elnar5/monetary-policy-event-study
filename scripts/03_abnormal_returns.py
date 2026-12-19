"""Phase 3: abnormal returns (AR) and cumulative abnormal returns (CAR) for every event.

Run from the project root (after 01_download_data.py and 02_design.py):
    .venv\\Scripts\\python.exe scripts\\03_abnormal_returns.py

Outputs (results/):
    ar_market.csv            Option A: daily AR for each event day (-1, 0, +1)
    car_market.csv           Option A: one row per event (mu, sigma, CAR, Var(CAR), SCAR, zero-mean CAR)
    market_model_params.csv  Option B: alpha, beta, sigma_eps, R^2, n per event x industry
    car_industries.csv       Option B: CAR, Var(CAR), SCAR (and raw cumulative return) per event x industry

All validation checks run first and on the real fits; the script stops if any check fails.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import abnormal as ab  # noqa: E402
from src import validation as val  # noqa: E402
from src.data import FF_FACTORS, FF_INDUSTRIES, load_csv, load_fomc_dates  # noqa: E402
from src.design import (  # noqa: E402
    EVENT_WINDOW, build_event_design, estimation_positions, fomc_exclusion_positions,
    window_positions,
)

RESULTS = ROOT / "results"


def compute(factors: pd.DataFrame, industries: pd.DataFrame, fomc: pd.DataFrame):
    calendar = factors.index
    design = build_event_design(calendar, fomc)
    exclusions = fomc_exclusion_positions(calendar, fomc)

    r = factors["Mkt-RF"].to_numpy()                                  # market excess return
    ind_ex = industries.sub(factors["RF"], axis=0)                     # industry EXCESS returns
    L = EVENT_WINDOW[1] - EVENT_WINDOW[0] + 1
    rel_days = np.arange(EVENT_WINDOW[0], EVENT_WINDOW[1] + 1)

    ar_rows, car_rows, param_rows, ind_rows, resid_means = [], [], [], [], {}
    sm_inputs = []  # a few real regressions kept for the statsmodels cross-check

    for _, ev in design.iterrows():
        est, _ = estimation_positions(ev.day0_pos, exclusions)
        evw = window_positions(ev.day0_pos, EVENT_WINDOW)
        key = str(ev.decision_date)

        # ---- Option A: constant-mean model on the market --------------------------------
        fit = ab.fit_constant_mean(r[est])
        ar = ab.abnormal_constant_mean(r[evw], fit["mu"])
        car = ab.cumulative(ar)
        var = ab.car_variance_constant_mean(fit["sigma"], fit["n"], L)
        resid_means[("market", key)] = (r[est] - fit["mu"]).mean()
        for k, p in enumerate(evw):
            ar_rows.append({"decision_date": key, "in_baseline": ev.in_baseline, "rel_day": rel_days[k],
                            "date": calendar[p].date(), "mkt_excess": r[p], "mu_hat": fit["mu"], "ar": ar[k]})
        car_rows.append({
            "decision_date": key, "type": ev.type, "in_baseline": ev.in_baseline, "day0_date": ev.day0_date,
            "n_est": fit["n"], "mu_hat": fit["mu"], "sigma_hat": fit["sigma"],
            "car": car, "var_car": var, "sd_car": np.sqrt(var), "scar": ab.standardize(car, var),
            "car_zero_mean": r[evw].sum(),            # Phase 6 robustness: mu set to 0
            "est_contains_covid_crash": ev.est_contains_covid_crash,
        })

        # ---- Option B: market model on each industry --------------------------------------
        x_est, x_ev = r[est], r[evw]
        for ind in ind_ex.columns:
            y = ind_ex[ind].to_numpy()
            mm = ab.fit_market_model(y[est], x_est)
            ar_i = ab.abnormal_market_model(y[evw], x_ev, mm["alpha"], mm["beta"])
            car_i = ab.cumulative(ar_i)
            var_i = ab.car_variance_market_model(mm["sigma_eps"], mm["xtx_inv"], x_ev)
            resid_means[(ind, key)] = (y[est] - mm["alpha"] - mm["beta"] * x_est).mean()
            param_rows.append({"decision_date": key, "in_baseline": ev.in_baseline, "industry": ind,
                               "n_est": mm["n"], "alpha_hat": mm["alpha"], "beta_hat": mm["beta"],
                               "sigma_eps_hat": mm["sigma_eps"], "r2": mm["r2"]})
            ind_rows.append({"decision_date": key, "in_baseline": ev.in_baseline, "industry": ind,
                             "car": car_i, "var_car": var_i, "sd_car": np.sqrt(var_i),
                             "scar": ab.standardize(car_i, var_i), "car_raw_excess": y[evw].sum()})
            sm_inputs.append((y[est], x_est, x_ev))

    return (pd.DataFrame(ar_rows), pd.DataFrame(car_rows), pd.DataFrame(param_rows),
            pd.DataFrame(ind_rows), pd.Series(resid_means), sm_inputs)


def run_checks(ar_m, car_m, ind_car, resid_means, sm_inputs) -> bool:
    checks = {}
    checks["1. known-answer test (alpha=0.01, beta=1.3)"] = val.check_known_answer()

    worst = 0.0
    for y, x, x_ev in sm_inputs:  # ALL 1,068 real regressions
        ok, w = val.check_against_statsmodels(y, x, x_ev)
        worst = max(worst, w)
    checks["2. closed-form OLS == statsmodels OLS (all real regressions)"] = (
        worst < 1e-8, f"largest abs difference across {len(sm_inputs)} regressions = {worst:.2e}")

    checks["3. estimation-window ARs average exactly 0"] = val.check_estimation_residuals_mean_zero(resid_means)

    per_event = ar_m.groupby("decision_date")["ar"].agg(["sum", "size"])
    merged = car_m.set_index("decision_date").join(per_event)
    ok4 = (merged["size"] == 3).all() and np.allclose(merged["sum"], merged["car"], atol=1e-12)
    checks["4. every event has 3 event days and CAR = sum of ARs"] = (ok4, f"{len(merged)} events checked")

    checks["5. Var(CAR) formulas reproduce SD(SCAR)~1 under no effect (simulation)"] = val.check_variance_formulas()

    ok6 = np.isfinite(ind_car[["car", "var_car", "scar"]]).all().all() and np.isfinite(car_m[["car", "scar"]]).all().all()
    checks["6. no missing / infinite values in outputs"] = (bool(ok6), "")

    print("=== CHECKS ===")
    for name, (ok, msg) in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {msg}" if msg else ""))
    return all(ok for ok, _ in checks.values())


def summarize(car_m, params, ind_car):
    b = car_m[car_m.in_baseline == 1]
    pd.set_option("display.width", 200)
    print("\n=== OPTION A: market, 87 baseline events (percent) ===")
    print(b[["mu_hat", "sigma_hat", "car", "car_zero_mean", "scar"]].describe()
          .loc[["mean", "50%", "std", "min", "max"]].round(3).to_string())
    print(f"\nShare of events with CAR > 0: {(b.car > 0).mean():.0%}")
    print(f"Mean |CAR - zero-mean CAR| (effect of subtracting mu): {(b.car - b.car_zero_mean).abs().mean():.3f}%"
          f"  (max {(b.car - b.car_zero_mean).abs().max():.3f}%)")
    print(f"SD of SCAR across events: {b.scar.std():.2f}   (about 1.0 if FOMC windows are as noisy as normal days)")
    print(f"Events with |SCAR| > 1.96: {(b.scar.abs() > 1.96).sum()} of {len(b)}  "
          f"(about {0.05 * len(b):.1f} expected by chance if there were no effect)")
    print("\nFive largest |CAR| events:")
    top = b.reindex(b.car.abs().sort_values(ascending=False).index).head(5)
    print(top[["decision_date", "car", "sigma_hat", "scar", "est_contains_covid_crash"]].round(3).to_string(index=False))

    print("\nThe 2 emergency cuts (excluded from baseline):")
    print(car_m[car_m.in_baseline == 0][["decision_date", "day0_date", "car", "scar"]].round(3).to_string(index=False))

    pb = params[params.in_baseline == 1].groupby("industry")[["beta_hat", "alpha_hat", "r2"]].mean()
    ib = ind_car[ind_car.in_baseline == 1].groupby("industry").agg(
        mean_car=("car", "mean"), mean_raw=("car_raw_excess", "mean"))
    gap = ind_car[ind_car.in_baseline == 1].assign(g=lambda d: (d.car - d.car_raw_excess).abs()).groupby("industry")["g"].mean()
    tab = pb.join(ib[["mean_car", "mean_raw"]]).assign(mean_abs_car_minus_raw=gap).sort_values("beta_hat")
    print("\n=== OPTION B: 12 industries, averages over 87 baseline events ===")
    print(tab.round(3).to_string())
    print(f"\nAverage beta across industries: {pb.beta_hat.mean():.3f}")


def main():
    factors = load_csv(FF_FACTORS)
    industries = load_csv(FF_INDUSTRIES)
    fomc = load_fomc_dates()

    ar_m, car_m, params, ind_car, resid_means, sm_inputs = compute(factors, industries, fomc)

    if not run_checks(ar_m, car_m, ind_car, resid_means, sm_inputs):
        sys.exit("A check FAILED: results not written.")

    ar_m.to_csv(RESULTS / "ar_market.csv", index=False)
    car_m.to_csv(RESULTS / "car_market.csv", index=False)
    params.to_csv(RESULTS / "market_model_params.csv", index=False)
    ind_car.to_csv(RESULTS / "car_industries.csv", index=False)
    print("\nWrote results/ar_market.csv, car_market.csv, market_model_params.csv, car_industries.csv")

    summarize(car_m, params, ind_car)


if __name__ == "__main__":
    main()
