"""Phase 6: robustness.

Run from the project root (after 05_regimes.py and 01b_download_extended.py):
    .venv\\Scripts\\python.exe scripts\\06_robustness.py

A  VIX-matched placebo studies + difference-in-differences (decides the D1 regime question)
   PRE-SPECIFIED RULE: the Phase 5 D1 regime pattern counts as an FOMC effect only if the
   placebo DiD p < 0.05 for the median rule; otherwise it is attributed to volatility clustering.
B  alternative event windows [0,0], [0,+1], [-1,-1]
C  zero-mean model
D  including the 2 emergency cuts
E  COVID sensitivity (drop 7 flagged events; remove the crash from estimation windows)
F  extended sample 2012-2025 (separate data vintage) + vintage check
G  multiple testing: Holm for the 3 confirmatory market tests, Benjamini-Hochberg for the
   48 exploratory industry tests

Outputs (results/): placebo_studies.csv, placebo_did.csv, placebo_size.csv, placebo_matching.csv,
robustness_windows_models.csv, robustness_extended_sample.csv, multiple_testing.csv
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from src.data import FF_FACTORS, load_csv, load_fomc_dates  # noqa: E402
from src.design import build_event_design, fomc_exclusion_positions  # noqa: E402
from src.multiple_testing import benjamini_hochberg, holm  # noqa: E402
from src.placebo import (  # noqa: E402
    MIN_GAP, did_summary, draw_studies, eligible_positions, match_pools, study_statistics,
)
from src.regimes import align_vix, classify, vix_features  # noqa: E402
from src.robustness import market_event_stats, primary_tests  # noqa: E402

RESULTS = ROOT / "results"
COVID_EST_DROP = ("2020-02-24", "2020-04-30")
DID_STATS = ["mean CAR", "mean SCAR", "D1 (pooled)", "diff CAR (median)", "diff SCAR (median)",
             "diff D1 (median)", "diff D1 (trailing)", "diff D1 (avg5)", "D1 slope per +10 VIX"]
CHECKS = {}


def record(name, ok, msg=""):
    CHECKS[name] = (bool(ok), msg)


# ------------------------------------------------------------------------------------------
def load_main():
    factors = load_csv(FF_FACTORS)
    cal = factors.index
    r = factors["Mkt-RF"].to_numpy()
    vix = align_vix(load_csv("VIXCLS")["VIXCLS"], cal)
    fomc = load_fomc_dates()
    design = pd.read_csv(RESULTS / "event_design.csv")
    reg = pd.read_csv(RESULTS / "regime_classification.csv")
    b = (reg.merge(design[["decision_date", "day0_pos", "est_contains_covid_crash"]], on="decision_date")
         .sort_values("decision_date").reset_index(drop=True))
    return cal, r, vix, fomc, design, b


def part_a_placebo(cal, r, vix, fomc, b):
    exclusions = fomc_exclusion_positions(cal, fomc)
    fomc_pos = np.array(sorted(exclusions))

    # Check 1: the generic pipeline reproduces Phase 3/5 numbers on the real FOMC dates
    real = market_event_stats(r, cal, b.day0_pos, exclusions)
    worst = max(np.abs(real.car - b.car).max(), np.abs(real.scar - b.scar).max(), np.abs(real.d1 - b.d1).max())
    record("1. placebo pipeline reproduces Phase 3 CAR/SCAR/D1 on the 87 real dates", worst < 1e-12,
           f"largest abs difference = {worst:.1e}")

    # Eligible ordinary days
    elig = eligible_positions(len(cal), fomc_pos, int(b.day0_pos.min()), int(b.day0_pos.max()))
    dist = np.abs(elig[:, None] - fomc_pos[None, :]).min(axis=1)
    record("2. eligibility: every placebo day >= 6 trading days from any FOMC decision",
           dist.min() >= MIN_GAP, f"{len(elig)} eligible days, minimum distance {dist.min()} trading days")
    E = market_event_stats(r, cal, elig, exclusions)
    E["vix_m2"] = vix[elig - 2]
    E["date"] = cal[elig]

    # Matching
    pools, mq = match_pools(b.day0_pos.to_numpy(), b.vix_m2.to_numpy(), elig, E.vix_m2.to_numpy())
    mq.insert(0, "decision_date", b.decision_date)
    record("3. matching: every event has a full pool of 10 look-alike days",
           all(len(p) == 10 for p in pools),
           f"candidates within +/-6 months: min {mq.n_candidates.min()}; mean |VIX gap| {mq.mean_abs_vix_gap.mean():.2f} "
           f"points (worst event {mq.mean_abs_vix_gap.max():.2f}); largest single gap {mq.max_abs_vix_gap.max():.2f}")

    labels = {k: b[f"high_{k}"].to_numpy() for k in ["median", "trailing", "avg5"]}
    vix_ev = b.vix_m2.to_numpy()
    fomc_st = study_statistics(b.car.to_numpy(), b.scar.to_numpy(), b.d1.to_numpy(), labels, vix_ev)

    studies = draw_studies(pools)
    car, scar, d1 = E.car.to_numpy(), E.scar.to_numpy(), E.d1.to_numpy()
    placebo = pd.DataFrame([study_statistics(car[ix], scar[ix], d1[ix], labels, vix_ev) for ix in studies])
    did = did_summary(fomc_st, placebo, DID_STATS)

    pcols = [c for c in placebo.columns if c.startswith("p: ")]
    size = pd.DataFrame({"analytic_test": [c[3:] for c in pcols],
                         "share_of_placebo_studies_with_p_lt_0.05": [(placebo[c] < 0.05).mean() for c in pcols],
                         "fomc_analytic_p": [fomc_st[c] for c in pcols]})

    # Unmatched benchmark: ordinary days in general
    rng = np.random.default_rng(99)
    unm = []
    for _ in range(2000):
        ix = np.sort(rng.choice(len(elig), size=len(b), replace=False))
        unm.append({"mean CAR": car[ix].mean(), "D1 (pooled)": d1[ix].mean()})
    unm = pd.DataFrame(unm)
    unm_did = did_summary(fomc_st, unm, ["mean CAR", "D1 (pooled)"]).assign(placebo="unmatched (random ordinary days)")
    thr = b.vix_m2.median()
    allday = {"E[SCAR^2] all ordinary days": float((E.scar ** 2).mean()),
              f"E[SCAR^2] ordinary days VIX(-2) > {thr:.2f}": float((E.scar[E.vix_m2 > thr] ** 2).mean()),
              f"E[SCAR^2] ordinary days VIX(-2) <= {thr:.2f}": float((E.scar[E.vix_m2 <= thr] ** 2).mean()),
              "share of ordinary days with VIX(-2) > threshold": float((E.vix_m2 > thr).mean())}

    placebo.insert(0, "study", np.arange(len(placebo)))
    did = pd.concat([did.assign(placebo="VIX- and time-matched"), unm_did], ignore_index=True)
    return did, placebo, size, mq, allday, fomc_st, len(elig)


# ------------------------------------------------------------------------------------------
def part_bcde_variants(cal, r, vix, fomc, design, b):
    exclusions = fomc_exclusion_positions(cal, fomc)
    lab = b[["day0_pos", "high_median", "est_contains_covid_crash"]]
    rows = []

    def run(name, stats, labels=lab):
        df = stats.merge(labels, on="day0_pos").sort_values("day0_pos")
        for t in primary_tests(df):
            rows.append({"variant": name, **t})

    pos = b.day0_pos
    run("baseline [-1,+1]", market_event_stats(r, cal, pos, exclusions))
    for w in [(0, 0), (0, 1), (-1, -1)]:
        run(f"window [{w[0]},{w[1]:+d}]".replace("+0", "0"), market_event_stats(r, cal, pos, exclusions, event_window=w))
    run("zero-mean model", market_event_stats(r, cal, pos, exclusions, zero_mean=True))
    base = market_event_stats(r, cal, pos, exclusions)
    keep = lab[~lab.est_contains_covid_crash.astype(bool)]
    run("COVID: drop 7 flagged events", base[base.day0_pos.isin(keep.day0_pos)], keep)
    run("COVID: crash removed from estimation windows",
        market_event_stats(r, cal, pos, exclusions, drop_est_dates=COVID_EST_DROP))

    emer = design[design.in_baseline == 0][["day0_pos"]].copy()
    thr = b.vix_m2.median()
    emer["high_median"] = (vix[emer.day0_pos - 2] > thr).astype(int)
    emer["est_contains_covid_crash"] = False
    lab89 = pd.concat([lab, emer], ignore_index=True)
    run("include 2 emergency cuts (N=89)",
        market_event_stats(r, cal, lab89.day0_pos, exclusions), lab89)
    return pd.DataFrame(rows), {int(p): float(vix[p - 2]) for p in emer.day0_pos}


# ------------------------------------------------------------------------------------------
def part_f_extended(b, thr_main):
    f = load_csv(FF_FACTORS + "_ext")
    cal = f.index
    r = f["Mkt-RF"].to_numpy()
    vix = align_vix(load_csv("VIXCLS_ext")["VIXCLS"], cal)
    fomc = load_fomc_dates(include_extended=True).copy()
    remap = {"pre_sample_ext": "pre_sample", "scheduled_ext": "scheduled", "pre_sample": "scheduled"}
    fomc["type"] = fomc["type"].replace(remap)
    fomc["in_baseline"] = (fomc["type"] == "scheduled").astype(int)

    design = build_event_design(cal, fomc)   # raises if coverage / windows / overlap checks fail
    be = design[design.in_baseline == 1].sort_values("day0_pos").reset_index(drop=True)
    record("5. extended design builds (coverage, window and overlap checks)", len(be) == 111,
           f"{len(be)} events {be.decision_date.min()} to {be.decision_date.max()}; "
           f"clean estimation days {be.est_days_clean.min()}-{be.est_days_clean.max()}")

    excl = fomc_exclusion_positions(cal, fomc)
    st = market_event_stats(r, cal, be.day0_pos, excl)
    st["decision_date"] = be.decision_date.astype(str).to_numpy()
    feats = vix_features(vix, be.day0_pos.to_numpy())
    st = pd.concat([st, feats, classify(feats)], axis=1)
    st["high_fixed"] = (st.vix_m2 > thr_main).astype(int)

    rows = []
    for name, col, sub in [
        ("extended 2012-2025, median re-computed (N=111)", "high_median", st),
        (f"extended 2012-2025, main threshold {thr_main:.2f} (N=111)", "high_fixed", st),
        ("extended data, 2015-2025 events only (vintage re-run, N=87)", "high_fixed",
         st[st.decision_date >= "2015"]),
    ]:
        for t in primary_tests(sub, col):
            rows.append({"variant": name, **t})
    ext_info = {"median VIX(-2), extended": float(st.vix_m2.median()),
                "n_high (median rule)": int(st.high_median.sum())}

    # Vintage check (diagnostic): new download vs the files the main analysis used
    fm = load_csv(FF_FACTORS)
    common = fm.index.intersection(f.index)
    d_mkt = float((fm.loc[common, "Mkt-RF"] - f.loc[common, "Mkt-RF"]).abs().max())
    d_rf = float((fm.loc[common, "RF"] - f.loc[common, "RF"]).abs().max())
    n_mkt = int(((fm.loc[common, "Mkt-RF"] - f.loc[common, "Mkt-RF"]).abs() > 0).sum())
    vm, ve = load_csv("VIXCLS")["VIXCLS"], load_csv("VIXCLS_ext")["VIXCLS"]
    cv = vm.index.intersection(ve.index)
    d_vix = float((vm.loc[cv] - ve.loc[cv]).abs().max())
    cmp = st[st.decision_date >= "2015"].merge(b[["decision_date", "car", "scar"]], on="decision_date",
                                              suffixes=("_ext", "_main"))
    d_car = float((cmp.car_ext - cmp.car_main).abs().max())
    d_scar = float((cmp.scar_ext - cmp.scar_main).abs().max())
    vintage = {"days compared": len(common), "max |diff| Mkt-RF": d_mkt, "days with any Mkt-RF difference": n_mkt,
               "max |diff| RF": d_rf, "max |diff| VIX": d_vix, "events compared": len(cmp),
               "max |diff| CAR (pct points)": d_car, "max |diff| SCAR": d_scar}
    return pd.DataFrame(rows), vintage, ext_info


# ------------------------------------------------------------------------------------------
def part_g_multiple_testing():
    im = pd.read_csv(RESULTS / "inference_market.csv").set_index("test")
    rt = pd.read_csv(RESULTS / "regime_tests.csv").set_index("comparison")
    conf = pd.DataFrame({
        "family": "confirmatory (market)",
        "test": ["Phase 4: mean CAR", "Phase 4: D1 SCAR^2 > expected", "Phase 5: diff mean CAR (high - low)"],
        "p": [im.loc["mean CAR", "p"], im.loc["D1 mean SCAR^2 > expected", "p"],
              rt.loc["diff mean CAR (high - low)", "p"]]})
    ii = pd.read_csv(RESULTS / "inference_industries.csv")
    ri = pd.read_csv(RESULTS / "regime_industries.csv")
    expl = pd.concat([
        pd.DataFrame({"test": "Phase 4: " + ii.industry + " " + ii.test, "p": ii.p}),
        pd.DataFrame({"test": "Phase 5: " + ri.industry + " diff mean CAR (high - low)", "p": ri.p}),
    ], ignore_index=True).assign(family="exploratory (industries)")
    out = []
    for fam, main_method in [(conf, "Holm"), (expl, "BH")]:
        fam = fam.copy()
        fam["p_holm"] = holm(fam.p)
        fam["p_bh"] = benjamini_hochberg(fam.p)
        fam["primary_correction"] = main_method
        fam["significant_after_primary_correction"] = (fam.p_holm if main_method == "Holm" else fam.p_bh) < 0.05
        out.append(fam)
    mt = pd.concat(out, ignore_index=True)[["family", "test", "p", "p_holm", "p_bh", "primary_correction",
                                            "significant_after_primary_correction"]]

    rng = np.random.default_rng(5)
    worst = 0.0
    for p in [conf.p.to_numpy(), expl.p.to_numpy(), rng.uniform(0, 0.2, 50), rng.uniform(0, 1, 7)]:
        worst = max(worst, np.abs(holm(p) - multipletests(p, method="holm")[1]).max(),
                    np.abs(benjamini_hochberg(p) - multipletests(p, method="fdr_bh")[1]).max())
    record("4. hand-coded Holm and BH == statsmodels multipletests", worst < 1e-12,
           f"largest abs difference = {worst:.1e} (4 sets of p-values)")
    return mt


# ------------------------------------------------------------------------------------------
def main():
    pd.set_option("display.width", 230)
    cal, r, vix, fomc, design, b = load_main()

    did, placebo, size, mq, allday, fomc_st, n_elig = part_a_placebo(cal, r, vix, fomc, b)
    var, emer_vix = part_bcde_variants(cal, r, vix, fomc, design, b)
    ext, vintage, ext_info = part_f_extended(b, b.vix_m2.median())
    mt = part_g_multiple_testing()

    print("=== CHECKS ===")
    for name, (ok, msg) in CHECKS.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}\n        {msg}")
    print("[INFO] 6. vintage check (diagnostic, does not stop the run):")
    for k, v in vintage.items():
        print(f"        {k}: {v:.6g}" if isinstance(v, float) else f"        {k}: {v}")
    print("[INFO] 2011-2013 FOMC dates: verified against federalreserve.gov historical pages and each date's "
          "press release before this run (see data/README.md)")
    if not all(ok for ok, _ in CHECKS.values()):
        sys.exit("A check FAILED: results not written.")

    placebo.to_csv(RESULTS / "placebo_studies.csv", index=False)
    did.to_csv(RESULTS / "placebo_did.csv", index=False)
    size.to_csv(RESULTS / "placebo_size.csv", index=False)
    mq.to_csv(RESULTS / "placebo_matching.csv", index=False)
    var.to_csv(RESULTS / "robustness_windows_models.csv", index=False)
    ext.to_csv(RESULTS / "robustness_extended_sample.csv", index=False)
    mt.to_csv(RESULTS / "multiple_testing.csv", index=False)

    print(f"\n=== A. PLACEBO ({n_elig} eligible ordinary days; 2,000 VIX- and time-matched studies) ===")
    cols = ["placebo", "statistic", "fomc", "placebo_mean", "placebo_sd", "did", "ci_low", "ci_high", "placebo_p"]
    print(did[cols].round(3).to_string(index=False))
    v = did[(did.statistic == "diff D1 (median)") & (did.placebo == "VIX- and time-matched")].iloc[0]
    verdict = "FOMC EFFECT" if v.placebo_p < 0.05 else "NOT an FOMC-specific effect -> attributed to volatility clustering"
    print(f"\nPRE-SPECIFIED D1 DECISION (median rule): DiD = {v.did:.3f}, placebo p = {v.placebo_p:.3f} -> {verdict}")
    print("\nOrdinary days, all eligible (no Fed):")
    for k, val in allday.items():
        print(f"   {k}: {val:.3f}")
    print("\nHow often our ANALYTIC tests 'reject' (p<0.05) on placebo studies (true size on real data; nominal 5%):")
    print(size.round(3).to_string(index=False))

    print("\n=== B-E. WINDOWS, ZERO-MEAN, COVID, EMERGENCY CUTS (estimate and p) ===")
    piv = var.pivot_table(index="variant", columns="test", values=["estimate", "p"], sort=False)
    order = ["mean CAR", "D1 (pooled)", "diff mean CAR", "diff mean SCAR", "diff D1"]
    print(piv.reindex(columns=pd.MultiIndex.from_product([["estimate", "p"], order])).round(3).to_string())
    print(f"(emergency cuts' VIX(-2): {', '.join(f'{x:.1f}' for x in emer_vix.values())} -> both high-VIX)")

    print("\n=== F. EXTENDED SAMPLE ===")
    print(f"   {ext_info}")
    piv = ext.pivot_table(index="variant", columns="test", values=["estimate", "p"], sort=False)
    print(piv.reindex(columns=pd.MultiIndex.from_product([["estimate", "p"], order])).round(3).to_string())

    print("\n=== G. MULTIPLE TESTING ===")
    print(mt[mt.family.str.startswith("confirmatory")].round(4).to_string(index=False))
    e = mt[mt.family.str.startswith("exploratory")].sort_values("p").head(8)
    print("\nExploratory family (48 tests), 8 smallest raw p-values:")
    print(e.round(4).to_string(index=False))
    print(f"Survivors: confirmatory (Holm) {int(mt[mt.family.str.startswith('confirmatory')].significant_after_primary_correction.sum())} of 3; "
          f"exploratory (BH) {int(mt[mt.family.str.startswith('exploratory')].significant_after_primary_correction.sum())} of 48")
    print("\nWrote results/placebo_*.csv, robustness_*.csv, multiple_testing.csv")


if __name__ == "__main__":
    main()
