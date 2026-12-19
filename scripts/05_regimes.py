"""Phase 5: do FOMC reactions differ between high- and low-VIX regimes?

Run from the project root (after 04_inference.py):
    .venv\\Scripts\\python.exe scripts\\05_regimes.py

Pre-specified roles:
    PRIMARY    diff in mean CAR (high - low), median split of VIX at day -2, Newey-West lag 3
    companion  diff in mean SCAR
    secondary  diff in D1 (SCAR^2 - expected): NOT interpreted until the Phase 6 VIX-matched
               placebo, because volatility clusters (high VIX -> volatile days anyway)

Outputs (results/):
    regime_classification.csv  per event: day -2 date, VIX features, regime under every rule
    regime_tests.csv           main comparisons + per-regime tests (median rule)
    regime_robustness.csv      other rules, continuous VIX regressions, lag sensitivity, leave-one-out
    regime_by_year.csv         high/low counts per year (regimes cluster in time)
    regime_industries.csv      Option B: diff in mean CAR per industry (UNADJUSTED, exploratory)
    regime_simulations.csv     size and power of the regime tests in simulated studies
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import validation as val  # noqa: E402
from src.data import FF_FACTORS, load_csv  # noqa: E402
from src.inference import (  # noqa: E402
    DEFAULT_LAGS, difference_test, expected_scar_sq, hac_regression, mean_test,
)
from src.regimes import RULES, VIX_OFFSET, align_vix, classify, vix_features  # noqa: E402
from scipy import stats  # noqa: E402

RESULTS = ROOT / "results"
OUTCOMES = {"mean CAR": "car", "mean SCAR": "scar", "D1 (SCAR^2 - expected)": "d1"}
ROLES = {"mean CAR": "PRIMARY", "mean SCAR": "companion", "D1 (SCAR^2 - expected)": "secondary (await placebo)"}


def build_events() -> pd.DataFrame:
    calendar = load_csv(FF_FACTORS).index
    vix = align_vix(load_csv("VIXCLS")["VIXCLS"], calendar)
    car = pd.read_csv(RESULTS / "car_market.csv")
    design = pd.read_csv(RESULTS / "event_design.csv")[["decision_date", "day0_pos"]]
    b = (car[car.in_baseline == 1].merge(design, on="decision_date")
         .sort_values("decision_date").reset_index(drop=True))          # time order for Newey-West
    feats = vix_features(vix, b.day0_pos.to_numpy())
    b = pd.concat([b, feats, classify(feats)], axis=1)
    b["vix_date"] = [calendar[p + VIX_OFFSET].date() for p in b.day0_pos]
    b["d1"] = b.scar ** 2 - expected_scar_sq(b.n_est - 1)
    return b


def main_tests(b: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, col in OUTCOMES.items():
        r = difference_test(b[col].to_numpy(), b.high_median.to_numpy())
        rows.append({"comparison": f"diff {name} (high - low)", "role": ROLES[name], **r})
        for label, g in [("high", b[b.high_median == 1]), ("low", b[b.high_median == 0])]:
            alt = "greater" if col == "d1" else "two-sided"
            m = mean_test(g[col].to_numpy(), 0.0, DEFAULT_LAGS, alt)
            rows.append({"comparison": f"{name} within {label}-VIX regime", "role": "per-regime",
                         "diff": m["estimate"], "se": m["se"], "t": m["t"], "df": m["df"], "p": m["p"],
                         "ci_low": m["ci_low"], "ci_high": m["ci_high"], "lags": m["lags"],
                         f"n_{label}": m["n"]})
    return pd.DataFrame(rows)


def robustness(b: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rule in RULES:                                                    # other thresholds
        d = b.dropna(subset=[f"high_{rule}"])
        for name, col in OUTCOMES.items():
            r = difference_test(d[col].to_numpy(), d[f"high_{rule}"].to_numpy())
            rows.append({"check": f"rule: {rule}", "outcome": name, **r})
    for name, col in OUTCOMES.items():                                    # continuous VIX
        X = np.column_stack([np.ones(len(b)), b.vix_m2.to_numpy() / 10])  # slope per 10 VIX points
        r = hac_regression(b[col].to_numpy(), X)
        slope, se, df = r["params"][1], r["se"][1], r["df"]
        q = stats.t.ppf(0.975, df)
        rows.append({"check": "continuous: slope per +10 VIX points", "outcome": name, "diff": slope, "se": se,
                     "t": slope / se, "df": df, "p": 2 * stats.t.sf(abs(slope / se), df),
                     "ci_low": slope - q * se, "ci_high": slope + q * se, "lags": DEFAULT_LAGS})
    for L in [None, 0, 1, 3, 6]:                                          # lag sensitivity
        for name, col in OUTCOMES.items():
            r = difference_test(b[col].to_numpy(), b.high_median.to_numpy(), lags=L)
            rows.append({"check": "lags: " + ("classic OLS" if L is None else f"NW {L}"), "outcome": name, **r})
    for i, dropped in enumerate(b.decision_date):                         # leave-one-out
        keep = np.arange(len(b)) != i
        for name, col in OUTCOMES.items():
            r = difference_test(b[col].to_numpy()[keep], b.high_median.to_numpy()[keep])
            rows.append({"check": "leave-one-out", "dropped_event": dropped, "outcome": name, **r})
    return pd.DataFrame(rows)


def industries(b: pd.DataFrame) -> pd.DataFrame:
    ind = pd.read_csv(RESULTS / "car_industries.csv")
    ind = ind[ind.in_baseline == 1].merge(b[["decision_date", "high_median"]], on="decision_date")
    rows = []
    for name, g in ind.sort_values("decision_date").groupby("industry"):
        rows.append({"industry": name, "note": "UNADJUSTED p (exploratory; corrected in Phase 6)",
                     **difference_test(g.car.to_numpy(), g.high_median.to_numpy())})
    return pd.DataFrame(rows)


def run_checks(b: pd.DataFrame):
    rng = np.random.default_rng(11)
    n = len(b)
    cases = [
        (b.car.to_numpy(), np.column_stack([np.ones(n), b.high_median])),
        (b.d1.to_numpy(), np.column_stack([np.ones(n), b.high_median])),
        (b.scar.to_numpy(), np.column_stack([np.ones(n), b.vix_m2])),
        (rng.standard_normal(200), np.column_stack([np.ones(200), rng.standard_normal((200, 2))])),
    ]
    checks = {
        "1. hand-coded regression Newey-West == statsmodels": val.check_hac_regression_vs_statsmodels(cases),
        "2. dummy coefficient == difference in group means": val.check_dummy_equals_difference(
            b.car.to_numpy(), b.high_median.to_numpy()),
    }
    sd_low = b.loc[b.high_median == 0, "car"].std()
    sd_high = b.loc[b.high_median == 1, "car"].std()
    size = val.simulate_regime_tests(sd_low, sd_high)
    checks["3. size: regime tests reject ~5% with no true difference (clustered regimes, unequal noise)"] = (
        all(0.035 <= v <= 0.07 for v in size.values()), ", ".join(f"{k}: {v:.3f}" for k, v in size.items()))
    mdd_planned = difference_test(b.car.to_numpy(), b.high_median.to_numpy())["mdd"]
    power = val.simulate_regime_tests(sd_low, sd_high, true_diff=mdd_planned)
    checks["4. power at the estimated MDD is ~80% (diff mean CAR)"] = (
        0.65 <= power["diff mean CAR"] <= 0.95, f"true diff = {mdd_planned:.2f}% -> power {power['diff mean CAR']:.3f}")
    print("=== CHECKS ===")
    for name, (ok, msg) in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}\n        {msg}")
    sims = pd.DataFrame([{"scenario": "no true difference", **size},
                         {"scenario": f"true diff in CAR = {mdd_planned:.2f}% (estimated MDD)", **power}])
    print(f"        (simulation calibrated on real CAR SDs: low {sd_low:.2f}%, high {sd_high:.2f}%)")
    return all(ok for ok, _ in checks.values()), sims


def report(b, main, rob, by_year, ind):
    pd.set_option("display.width", 220)
    med = b.vix_m2.median()
    print(f"\n=== CLASSIFICATION (VIX at close of day {VIX_OFFSET}) ===")
    print(f"Median VIX(-2) across 87 events = {med:.2f}; high = {b.high_median.sum()}, low = {(1 - b.high_median).sum()}")
    print(b.groupby("high_median").vix_m2.agg(["count", "mean", "min", "max"]).rename(index={0: "low", 1: "high"}).round(2).to_string())
    print("\nEvents per year (high / low):")
    print(by_year.T.to_string())

    print("\n=== MAIN COMPARISONS (median split, Newey-West lag 3) ===")
    cols = ["comparison", "role", "mean_high", "mean_low", "diff", "se", "t", "p", "ci_low", "ci_high", "mdd"]
    print(main[main.role != "per-regime"][cols].round(3).to_string(index=False))
    print("\nPer-regime tests (each vs 0; D1 one-sided):")
    print(main[main.role == "per-regime"][["comparison", "diff", "se", "t", "p", "ci_low", "ci_high"]].round(3).to_string(index=False))

    print("\n=== ROBUSTNESS: other rules and continuous VIX (diff or slope, p) ===")
    r = rob[rob.check.str.startswith(("rule", "continuous"))]
    tab = r.pivot_table(index="check", columns="outcome", values=["diff", "p"], sort=False)
    print(tab.round(3).to_string())
    counts = rob[rob.check.str.startswith("rule") & (rob.outcome == "mean CAR")][["check", "n_high", "n_low"]]
    print(counts.to_string(index=False))

    print("\n=== LAG SENSITIVITY (p-values) ===")
    lg = rob[rob.check.str.startswith("lags")].pivot_table(index="outcome", columns="check", values="p", sort=False)
    print(lg.round(3).to_string())

    print("\n=== LEAVE-ONE-OUT ===")
    loo = rob[rob.check == "leave-one-out"]
    for name in OUTCOMES:
        g = loo[loo.outcome == name]
        full_p = main.set_index("comparison").loc[f"diff {name} (high - low)", "p"]
        lo, hi = g.loc[g.t.idxmin()], g.loc[g.t.idxmax()]
        print(f"diff {name:25s} t from {lo.t:6.2f} (drop {lo.dropped_event}) to {hi.t:6.2f} (drop {hi.dropped_event}); "
              f"conclusion at 5% flips in {((g.p < 0.05) != (full_p < 0.05)).sum()} of {len(g)}")

    print("\n=== INDUSTRIES: diff in mean CAR, high - low (UNADJUSTED) ===")
    print(ind[["industry", "mean_high", "mean_low", "diff", "ci_low", "ci_high", "p"]].sort_values("diff").round(3).to_string(index=False))
    print(f"Unadjusted p < 0.05: {(ind.p < 0.05).sum()} of {len(ind)} (about {0.05 * len(ind):.1f} expected by chance)")


def main():
    b = build_events()
    ok, sims = run_checks(b)
    if not ok:
        sys.exit("A check FAILED: results not written.")

    main_res = main_tests(b)
    rob = robustness(b)
    by_year = (b.assign(year=b.decision_date.str[:4], regime=b.high_median.map({1: "high", 0: "low"}))
               .groupby(["year", "regime"]).size().unstack(fill_value=0)[["high", "low"]])
    ind = industries(b)

    keep = ["decision_date", "day0_date", "vix_date", "vix_m2", "vix_avg5", "vix_trailing_median"] + \
           [f"high_{r}" for r in RULES] + ["car", "scar", "d1"]
    b[keep].to_csv(RESULTS / "regime_classification.csv", index=False)
    main_res.to_csv(RESULTS / "regime_tests.csv", index=False)
    rob.to_csv(RESULTS / "regime_robustness.csv", index=False)
    by_year.to_csv(RESULTS / "regime_by_year.csv")
    ind.to_csv(RESULTS / "regime_industries.csv", index=False)
    sims.to_csv(RESULTS / "regime_simulations.csv", index=False)
    report(b, main_res, rob, by_year, ind)
    print("\nWrote results/regime_*.csv")


if __name__ == "__main__":
    main()
