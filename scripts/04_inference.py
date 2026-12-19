"""Phase 4: do FOMC decisions move the market? Mean tests and dispersion tests.

Run from the project root (after 03_abnormal_returns.py):
    .venv\\Scripts\\python.exe scripts\\04_inference.py

Pre-specified PRIMARY tests (fixed before seeing any p-value):
    * mean effect : mean CAR = 0, two-sided, Newey-West lag 3
    * dispersion  : D1, E[SCAR^2] > E[SCAR^2 | no effect], one-sided
Everything else is a companion, secondary, or robustness result.

Outputs (results/):
    inference_market.csv             all market tests (lag 3)
    inference_lag_sensitivity.csv    same tests with naive SE and Newey-West lags 0, 1, 3, 6
    inference_leave_one_out.csv      each test re-run 87 times, dropping one event each time
    inference_industries.csv         Option B per industry (UNADJUSTED, exploratory)
    inference_simulations.csv        size and power of each test in simulated studies
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import validation as val  # noqa: E402
from src.inference import DEFAULT_LAGS, expected_abs_scar, expected_scar_sq, mean_test  # noqa: E402

RESULTS = ROOT / "results"
LAG_GRID = [None, 0, 1, 3, 6]  # None = naive SE


def market_test_specs(b: pd.DataFrame) -> dict:
    """The four market tests as (data, benchmark, alternative, role). nu = n_est - 1 (constant mean)."""
    nu = b["n_est"].to_numpy() - 1
    return {
        "mean CAR": (b["car"].to_numpy(), 0.0, "two-sided", "PRIMARY (mean)"),
        "mean SCAR (BMP)": (b["scar"].to_numpy(), 0.0, "two-sided", "companion"),
        "D1 mean SCAR^2 > expected": (b["scar"].to_numpy() ** 2, expected_scar_sq(nu), "greater", "PRIMARY (dispersion)"),
        "D2 mean |SCAR| > expected": (np.abs(b["scar"].to_numpy()), expected_abs_scar(nu), "greater", "secondary"),
    }


def run_market(b: pd.DataFrame):
    specs = market_test_specs(b)
    main, lagrows, loo = [], [], []
    for name, (x, bench, alt, role) in specs.items():
        main.append({"test": name, "role": role, **mean_test(x, bench, DEFAULT_LAGS, alt)})
        for L in LAG_GRID:
            r = mean_test(x, bench, L, alt)
            lagrows.append({"test": name, "se_type": "naive" if L is None else f"NW lag {L}",
                            "estimate": r["estimate"], "se": r["se"], "t": r["t"], "p": r["p"]})
        bench_arr = np.broadcast_to(np.asarray(bench, dtype=float), x.shape)
        for i, d in enumerate(b["decision_date"]):
            keep = np.arange(len(x)) != i
            r = mean_test(x[keep], bench_arr[keep], DEFAULT_LAGS, alt)
            loo.append({"test": name, "dropped_event": d, "estimate": r["estimate"], "t": r["t"], "p": r["p"]})
    return pd.DataFrame(main), pd.DataFrame(lagrows), pd.DataFrame(loo)


def run_industries(ind: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
    d = ind[ind.in_baseline == 1].merge(params[["decision_date", "industry", "n_est"]],
                                        on=["decision_date", "industry"]).sort_values("decision_date")
    rows = []
    for name, g in d.groupby("industry"):
        nu = g["n_est"].to_numpy() - 2  # market model: two fitted parameters
        scar = g["scar"].to_numpy()
        for test, x, bench, alt in [("mean CAR", g["car"].to_numpy(), 0.0, "two-sided"),
                                    ("mean SCAR (BMP)", scar, 0.0, "two-sided"),
                                    ("D1 mean SCAR^2 > expected", scar ** 2, expected_scar_sq(nu), "greater")]:
            rows.append({"industry": name, "test": test, "note": "UNADJUSTED p (exploratory; corrected in Phase 6)",
                         **mean_test(x, bench, DEFAULT_LAGS, alt)})
    return pd.DataFrame(rows)


def run_checks(b: pd.DataFrame):
    checks, sims = {}, []
    rng = np.random.default_rng(7)
    ar1 = np.zeros(300)
    for t in range(1, 300):  # an autocorrelated series, where lags actually matter
        ar1[t] = 0.5 * ar1[t - 1] + rng.standard_normal()
    nu = b["n_est"].to_numpy() - 1
    series = [b["car"].to_numpy(), b["scar"].to_numpy(), b["scar"].to_numpy() ** 2 - expected_scar_sq(nu),
              rng.standard_normal(87), ar1]
    checks["1. hand-coded Newey-West == statsmodels HAC"] = val.check_newey_west_vs_statsmodels(series)
    checks["2. expected SCAR^2 and |SCAR| under no effect"] = val.check_expected_scar_moments()

    settings = [
        ("size: no effect, normal returns", dict(), "gate_size"),
        ("size: no effect, fat-tailed t(4) returns", dict(fat_tails=True), "diagnostic"),
        ("power: true mean CAR = +0.6% every event", dict(mean_effect=0.6), "gate_power_mean"),
        ("power: event-day volatility x1.5", dict(vol_mult=1.5), "gate_power_disp"),
        ("power: event-day volatility x1.10", dict(vol_mult=1.10), "diagnostic"),
    ]
    for label, kw, kind in settings:
        rates = val.simulate_rejection_rates(**kw)
        sims.append({"scenario": label, **rates})
        if kind == "gate_size":
            ok = all(0.035 <= v <= 0.065 for v in rates.values())
            checks["3. size: every test rejects ~5% when there is no effect"] = (ok, _fmt(rates))
        elif kind == "gate_power_mean":
            ok = rates["mean CAR"] > 0.6
            checks["4. power: mean CAR test detects a +0.6% effect"] = (ok, _fmt(rates))
        elif kind == "gate_power_disp":
            ok = rates["D1 SCAR^2"] > 0.9
            checks["5. power: D1 detects event-day volatility x1.5"] = (ok, _fmt(rates))

    print("=== CHECKS ===")
    for name, (ok, msg) in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}\n        {msg}")
    print("\n=== SIMULATED REJECTION RATES (2,000 studies of 87 events each, 5% level) ===")
    sim = pd.DataFrame(sims).set_index("scenario")
    print(sim.round(3).to_string())
    return all(ok for ok, _ in checks.values()), sim


def _fmt(rates: dict) -> str:
    return ", ".join(f"{k}: {v:.3f}" for k, v in rates.items())


def report(main, lags, loo, b, ind_res):
    pd.set_option("display.width", 220)
    print("\n=== MARKET: 87 baseline events, Newey-West lag 3 ===")
    cols = ["test", "role", "mean_x", "mean_benchmark", "estimate", "se_naive", "se", "t", "p", "ci_low", "ci_high"]
    print(main[cols].round(4).to_string(index=False))

    d1 = main.set_index("test").loc["D1 mean SCAR^2 > expected"]
    e2 = d1["mean_benchmark"]
    print(f"\nD1 as a variance ratio: {d1['mean_x'] / e2:.3f}  "
          f"(95% CI {(e2 + d1['ci_low']) / e2:.3f} to {(e2 + d1['ci_high']) / e2:.3f}); "
          f"in SD terms x{np.sqrt(d1['mean_x'] / e2):.3f}")
    exp_abs_car = np.sqrt(2 / np.pi) * b["sd_car"]
    print(f"Mean |CAR| = {b['car'].abs().mean():.3f}%  vs  expected under no effect {exp_abs_car.mean():.3f}%  "
          f"(ratio {b['car'].abs().mean() / exp_abs_car.mean():.2f})")

    print("\n=== LAG SENSITIVITY (t-statistics) ===")
    print(lags.pivot(index="test", columns="se_type", values="t")[["naive", "NW lag 0", "NW lag 1", "NW lag 3", "NW lag 6"]]
          .round(2).to_string())
    print("\n=== LAG SENSITIVITY (p-values) ===")
    print(lags.pivot(index="test", columns="se_type", values="p")[["naive", "NW lag 0", "NW lag 1", "NW lag 3", "NW lag 6"]]
          .round(3).to_string())

    print("\n=== LEAVE-ONE-OUT (drop each event once) ===")
    for name, g in loo.groupby("test", sort=False):
        full_p = main.set_index("test").loc[name, "p"]
        lo, hi = g.loc[g.t.idxmin()], g.loc[g.t.idxmax()]
        flips = ((g.p < 0.05) != (full_p < 0.05)).sum()
        print(f"{name:28s} t range {lo.t:6.2f} (drop {lo.dropped_event}) to {hi.t:6.2f} (drop {hi.dropped_event});"
              f"  p range {g.p.min():.3f}-{g.p.max():.3f};  conclusion at 5% flips in {flips} of {len(g)}")

    print("\n=== INDUSTRIES (Option B), UNADJUSTED p-values, exploratory ===")
    piv = ind_res.pivot(index="industry", columns="test", values="p")
    est = ind_res[ind_res.test == "mean CAR"].set_index("industry")["estimate"].rename("mean CAR %")
    out = pd.concat([est, piv], axis=1).sort_values("mean CAR %")
    print(out.round(3).to_string())
    print(f"Tests with unadjusted p < 0.05: {(ind_res.p < 0.05).sum()} of {len(ind_res)} "
          f"(about {0.05 * len(ind_res):.1f} expected by chance)")


def main():
    car = pd.read_csv(RESULTS / "car_market.csv")
    b = car[car.in_baseline == 1].sort_values("decision_date").reset_index(drop=True)  # time order for NW
    ind = pd.read_csv(RESULTS / "car_industries.csv")
    params = pd.read_csv(RESULTS / "market_model_params.csv")

    ok, sim = run_checks(b)
    if not ok:
        sys.exit("A check FAILED: results not written.")

    main_res, lags, loo = run_market(b)
    ind_res = run_industries(ind, params)

    main_res.to_csv(RESULTS / "inference_market.csv", index=False)
    lags.to_csv(RESULTS / "inference_lag_sensitivity.csv", index=False)
    loo.to_csv(RESULTS / "inference_leave_one_out.csv", index=False)
    ind_res.to_csv(RESULTS / "inference_industries.csv", index=False)
    sim.to_csv(RESULTS / "inference_simulations.csv")
    report(main_res, lags, loo, b, ind_res)
    print("\nWrote results/inference_*.csv")


if __name__ == "__main__":
    main()
