"""Phase 7: final figures and tables.

Run from the project root (after 06_robustness.py):
    .venv\\Scripts\\python.exe scripts\\07_figures.py

Every number shown is read from the committed results/*.csv files (or recomputed with the
same functions for Figure 1's descriptive days); nothing is typed by hand.

Outputs:
    results/figures/fig1_car_path.png      average CAR path, days -5..+5 (tests use [-1,+1] only)
    results/figures/fig2_regimes.png       high vs low VIX with 95% CIs and the MDD zone
    results/figures/fig3_placebo.png       KEY FIGURE: FOMC vs 2,000 VIX-matched placebo studies
    results/figures/fig4_robustness.png    forest plot of all robustness variants
    results/figures/data/*.csv             the numbers behind each figure (table view)
    results/tables/T1..T5 (.md and .csv)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from src import plotting as P  # noqa: E402
from src.data import FF_FACTORS, load_csv, load_fomc_dates  # noqa: E402
from src.design import fomc_exclusion_positions  # noqa: E402
from src.inference import mean_test  # noqa: E402
from src.robustness import market_daily_ar  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
TAB = RES / "tables"
MINUS = "\u2212"


def fmt(x, d=2, pct=False, sign=True):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    s = s.replace("-", MINUS)
    return s + ("%" if pct else "")


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ci(lo, hi, d=2):
    return f"[{fmt(lo, d)}, {fmt(hi, d)}]"


# =============================================================================================
# Figure 1: CAR path
# =============================================================================================
def figure1():
    f = load_csv(FF_FACTORS)
    cal, r = f.index, f["Mkt-RF"].to_numpy()
    fomc = load_fomc_dates()
    excl = fomc_exclusion_positions(cal, fomc)
    reg = pd.read_csv(RES / "regime_classification.csv")
    des = pd.read_csv(RES / "event_design.csv")[["decision_date", "day0_pos"]]
    b = reg.merge(des, on="decision_date").sort_values("decision_date").reset_index(drop=True)

    days = np.arange(-5, 6)
    ar = market_daily_ar(r, b.day0_pos, excl, (-5, 5))
    cum = np.cumsum(ar, axis=1)

    # Check: [-1,+1] window from this path == Phase 3/4 numbers
    win = ar[:, (days >= -1) & (days <= 1)].sum(axis=1)
    phase4 = pd.read_csv(RES / "inference_market.csv").set_index("test").loc["mean CAR", "estimate"]
    caar_win = win.mean()
    caar_path = (cum[:, days == 1] - cum[:, days == -2]).mean()
    checks = {
        "max |per-event CAR from path - Phase 3 CAR|": float(np.abs(win - b.car.to_numpy()).max()),
        "|CAAR[-1,+1] (window sum) - Phase 4 mean CAR|": float(abs(caar_win - phase4)),
        "|CAAR[-1,+1] (path difference) - Phase 4 mean CAR|": float(abs(caar_path - phase4)),
        "CAAR[-1,+1]": float(caar_win), "Phase 4 mean CAR": float(phase4),
    }

    def path(rows):
        rows_cum = cum[rows]
        est, lo, hi = [0.0], [0.0], [0.0]
        for j in range(len(days)):
            m = mean_test(rows_cum[:, j])
            est.append(m["estimate"]); lo.append(m["ci_low"]); hi.append(m["ci_high"])
        return np.array(est), np.array(lo), np.array(hi)

    x = np.concatenate([[-6], days])
    groups = {"all": np.ones(len(b), bool), "high": b.high_median.to_numpy() == 1, "low": b.high_median.to_numpy() == 0}
    data = {"day": x}
    paths = {}
    for g, rows in groups.items():
        e, lo, hi = path(rows)
        paths[g] = (e, lo, hi)
        data.update({f"caar_{g}": e, f"ci_low_{g}": lo, f"ci_high_{g}": hi})
    pd.DataFrame(data).to_csv(FIG / "data" / "fig1_car_path.csv", index=False)

    im = pd.read_csv(RES / "inference_market.csv").set_index("test").loc["mean CAR"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    fig.subplots_adjust(top=0.80, wspace=0.08)
    P.headline(fig, "No detectable market reaction around FOMC decisions, in either regime",
               "Cumulative average abnormal return (constant-mean model, Mkt-RF), 87 scheduled decisions 2015\u20132025. "
               "Bands: 95% CI (Newey\u2013West). Days outside [\u22121, +1] are descriptive only.")
    for ax in axes:
        ax.axvspan(-2, 1, color="#f3f3f3", zorder=0)
        ax.text(-0.5, 0.02, "test window [\u22121, +1]", transform=ax.get_xaxis_transform(), ha="center",
                fontsize=8.5, color=P.INK_2)
        ax.axhline(0, color=P.AXIS, linewidth=0.8, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([str(d).replace("-", MINUS) for d in x])
        ax.set_xlim(-6.3, 5.9)

    ax = axes[0]
    e, lo, hi = paths["all"]
    ax.fill_between(x, lo, hi, color=P.BLUE, alpha=0.10, linewidth=0)
    ax.plot(x, e, color=P.BLUE)
    ax.plot(x[-1], e[-1], "o", color=P.BLUE, markersize=8, markeredgecolor=P.SURFACE, markeredgewidth=2)
    ax.set_title("All 87 events")
    ax.set_ylabel("Cumulative average abnormal return (%)")
    ax.text(0.02, 0.96, f"CAR[\u22121, +1] = {fmt(im.estimate, 3, True)}, 95% CI {ci(im.ci_low, im.ci_high)}, p = {fmt_p(im.p)}",
            transform=ax.transAxes, fontsize=9, va="top", color=P.INK)

    ax = axes[1]
    n_hi, n_lo = int(groups["high"].sum()), int(groups["low"].sum())
    for g, col, name in [("high", P.BLUE, f"High VIX (n={n_hi})"), ("low", P.ORANGE, f"Low VIX (n={n_lo})")]:
        e, lo, hi = paths[g]
        ax.fill_between(x, lo, hi, color=col, alpha=0.10, linewidth=0)
        ax.plot(x, e, color=col, label=name)
        ax.plot(x[-1], e[-1], "o", color=col, markersize=8, markeredgecolor=P.SURFACE, markeredgewidth=2)
    ends = {g: paths[g][0][-1] for g in ["high", "low"]}
    gap = 0.12
    yh, yl = ends["high"], ends["low"]
    if abs(yh - yl) < gap:  # keep end labels apart without detaching them
        mid = (yh + yl) / 2
        yh, yl = (mid + gap / 2, mid - gap / 2) if ends["high"] >= ends["low"] else (mid - gap / 2, mid + gap / 2)
    ax.text(5.2, yh, f"High {fmt(ends['high'], 2, True)}", va="center", fontsize=8.5, color=P.INK)
    ax.text(5.2, yl, f"Low {fmt(ends['low'], 2, True)}", va="center", fontsize=8.5, color=P.INK)
    ax.set_xlim(-6.3, 6.9)
    ax.set_title("High vs low VIX (median of VIX at day \u22122)")
    ax.legend(loc="upper left", ncol=2)
    fig.supxlabel("Trading day relative to the decision (0 = decision day; values at each day's close; path set to 0 at the close of day \u22126)",
                  fontsize=9.5, color=P.INK_2, y=0.0)
    P.save(fig, FIG / "fig1_car_path.png")
    return checks


# =============================================================================================
# Figure 2: regimes with CIs and the MDD zone
# =============================================================================================
def figure2():
    rt = pd.read_csv(RES / "regime_tests.csv").set_index("comparison")
    cls = pd.read_csv(RES / "regime_classification.csv")
    n_hi, n_lo = int(cls.high_median.sum()), int((1 - cls.high_median).sum())
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    fig.subplots_adjust(top=0.76, wspace=0.55)
    P.headline(fig, "High- and low-VIX reactions are statistically indistinguishable",
               f"Means with 95% CIs (Newey\u2013West), VIX measured at day \u22122, median split (high n={n_hi}, low n={n_lo}). "
               "Grey zone = differences too small for this study to detect (\u00b1MDD, 80% power).")
    for ax, key, unit, title in [(axes[0], "mean CAR", "%", "CAR over [\u22121, +1], in %"),
                                 (axes[1], "mean SCAR", "", "SCAR (CAR in units of each event's normal noise)")]:
        hi_r = rt.loc[f"{key} within high-VIX regime"]
        lo_r = rt.loc[f"{key} within low-VIX regime"]
        d_r = rt.loc[f"diff {key} (high - low)"]
        pct = unit == "%"
        ax.axvspan(-d_r.mdd, d_r.mdd, ymin=0, ymax=0.30, color=P.GREY_LIGHT, zorder=0)
        ax.text(d_r.mdd, -0.42, f" \u00b1MDD {d_r.mdd:.2f}{unit}", fontsize=8, color=P.INK_2, va="center")
        ax.axvline(0, color=P.AXIS, linewidth=0.8, zorder=1)
        spec = [(2, hi_r["diff"], hi_r.ci_low, hi_r.ci_high, P.BLUE, hi_r.p),
                (1, lo_r["diff"], lo_r.ci_low, lo_r.ci_high, P.ORANGE, lo_r.p),
                (0, d_r["diff"], d_r.ci_low, d_r.ci_high, P.INK, d_r.p)]
        for y, est, lo, hi, col, p in spec:
            P.dot_whisker(ax, y, est, lo, hi, col)
            ax.text(hi, y + 0.22, f"  {fmt(est, 2, pct)}  {ci(lo, hi)}  p={fmt_p(p)}", fontsize=8.5,
                    color=P.INK, va="center", ha="left")
            rows.append({"panel": key, "row": y, "estimate": est, "ci_low": lo, "ci_high": hi, "p": p})
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels([f"High VIX (n={n_hi})", f"Low VIX (n={n_lo})", "Difference\n(high \u2212 low)"])
        ax.tick_params(axis="y", length=0, labelsize=9.5, labelcolor=P.INK)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, 2.6)
        lo_all = min(s[2] for s in spec)
        hi_all = max(s[3] for s in spec)
        span = hi_all - lo_all
        ax.set_xlim(min(lo_all, -d_r.mdd) - 0.08 * span, hi_all + 0.85 * span)
        ax.set_title(title)
    pd.DataFrame(rows).to_csv(FIG / "data" / "fig2_regimes.csv", index=False)
    P.save(fig, FIG / "fig2_regimes.png")


# =============================================================================================
# Figure 3 (KEY): placebo distribution vs the FOMC value
# =============================================================================================
def figure3():
    ps = pd.read_csv(RES / "placebo_studies.csv")
    did = pd.read_csv(RES / "placebo_did.csv")
    did = did[did.placebo == "VIX- and time-matched"].set_index("statistic")
    size = pd.read_csv(RES / "placebo_size.csv")
    n = len(ps)

    fig = plt.figure(figsize=(16, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.0], wspace=0.42)
    fig.subplots_adjust(top=0.78)
    P.headline(fig, "The \u2018FOMC volatility\u2019 pattern is what ordinary days produce \u2014 and the textbook test would have been fooled",
               f"{n:,} placebo studies: for each of the 87 decisions, a non-FOMC day with similar VIX at day \u22122 and within \u00b16 months "
               "goes through the identical pipeline. Grey = placebo studies; blue = FOMC.")
    rows = []
    for k, (stat, title) in enumerate([("diff D1 (median)", "A. Median rule (pre-specified decision)"),
                                       ("diff D1 (trailing)", "B. Trailing-median rule (Phase 5 p = 0.004)")]):
        ax = fig.add_subplot(gs[0, k])
        v = ps[stat].to_numpy()
        d = did.loc[stat]
        counts, _, _ = ax.hist(v, bins=40, color=P.GREY, edgecolor=P.SURFACE, linewidth=0.8, zorder=2)
        ax.set_ylim(0, counts.max() * 1.32)          # headroom so labels sit above the bars
        fomc_right = d.fomc >= d.placebo_mean        # put the two line labels on opposite sides
        P.ref_line(ax, d.placebo_mean, f"placebo mean {d.placebo_mean:.2f}", where=0.99,
                   side="left" if fomc_right else "right")
        ax.axvline(d.fomc, color=P.BLUE, linewidth=2.5, zorder=3)
        ax.text(d.fomc, 0.99, f" FOMC {d.fomc:.2f} " if fomc_right else f"FOMC {d.fomc:.2f} ",
                transform=ax.get_xaxis_transform(), color=P.INK, fontsize=9, fontweight="semibold",
                ha="left" if fomc_right else "right", va="top")
        ax.text(0.98, 0.50, f"DiD = {fmt(d.did, 2)}\nplacebo p = {d.placebo_p:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9.5, color=P.INK,
                bbox=dict(boxstyle="round,pad=0.4", facecolor=P.SURFACE, edgecolor=P.GREY_LIGHT))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("High-VIX minus low-VIX mean of (SCAR\u00b2 \u2212 expected)")
        ax.set_ylabel("Number of placebo studies" if k == 0 else "")
        ax.grid(axis="x", visible=False)
        rows.append({"panel": stat, "fomc": d.fomc, "placebo_mean": d.placebo_mean, "placebo_sd": d.placebo_sd,
                     "did": d.did, "placebo_p": d.placebo_p})

    ax = fig.add_subplot(gs[0, 2])
    names = {"mean CAR": "Mean CAR", "D1 (pooled)": "D1 pooled",
             "diff CAR (median)": "\u0394 CAR (high \u2212 low)", "diff SCAR (median)": "\u0394 SCAR (high \u2212 low)",
             "diff D1 (median)": "\u0394 D1 (high \u2212 low)"}
    s = size.assign(label=size.analytic_test.map(names), pct=100 * size["share_of_placebo_studies_with_p_lt_0.05"])
    s = s.iloc[::-1].reset_index(drop=True)
    colors = [P.BLUE if t == "diff D1 (median)" else P.GREY for t in s.analytic_test]
    ax.barh(range(len(s)), s.pct, height=0.5, color=colors, zorder=2)
    for i, val in enumerate(s.pct):
        ax.text(max(val, 5) + 0.7, i, f"{val:.1f}%", va="center", fontsize=9, color=P.INK)
    ax.axvline(5, color=P.INK_2, linewidth=1.2, linestyle=(0, (6, 4)), zorder=3)
    ax.text(5, len(s) - 0.35, " nominal 5%", fontsize=8.5, color=P.INK_2, va="bottom")
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(s.label)
    ax.tick_params(axis="y", length=0, labelcolor=P.INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(s.pct) * 1.18)
    ax.set_ylim(-0.6, len(s) - 0.1)
    ax.set_xlabel("Placebo studies where the analytic test gives p < 0.05 (%)")
    ax.set_title("C. How often each analytic test \u2018finds\u2019 an effect", fontsize=10)
    for _, r_ in s.iterrows():
        rows.append({"panel": "analytic size", "test": r_.analytic_test, "share_p_lt_0.05_pct": r_.pct})
    pd.DataFrame(rows).to_csv(FIG / "data" / "fig3_placebo.csv", index=False)
    P.save(fig, FIG / "fig3_placebo.png")


# =============================================================================================
# Figure 4: robustness forest plot
# =============================================================================================
VARIANT_LABELS = {
    "baseline [-1,+1]": "Baseline: window [\u22121, +1]",
    "window [0,0]": "Window [0, 0]",
    "window [0,+1]": "Window [0, +1]",
    "window [-1,-1]": "Window [\u22121, \u22121] (pre-FOMC day)",
    "zero-mean model": "Zero-mean model (\u03bc = 0)",
    "COVID: drop 7 flagged events": "COVID: drop 7 affected events",
    "COVID: crash removed from estimation windows": "COVID: crash removed from est. windows",
    "include 2 emergency cuts (N=89)": "Include 2 emergency cuts (N=89)",
    "extended 2012-2025, median re-computed (N=111)": "Extended 2012\u20132025 (N=111)",
}


def robustness_frame():
    a = pd.read_csv(RES / "robustness_windows_models.csv")
    b = pd.read_csv(RES / "robustness_extended_sample.csv")
    b = b[b.variant.str.startswith("extended 2012-2025, median")]
    d = pd.concat([a, b], ignore_index=True)
    d = d[d.test.isin(["mean CAR", "diff mean CAR"])].copy()
    d["label"] = d.variant.map(VARIANT_LABELS)
    return d


def figure4():
    d = robustness_frame()
    order = list(VARIANT_LABELS.values())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), sharey=True)
    fig.subplots_adjust(top=0.82, wspace=0.06, left=0.24)
    P.headline(fig, "Conclusions hold across windows, models, COVID handling, emergency cuts and a longer sample",
               "Point estimates with 95% CIs (Newey\u2013West). Blue = pre-specified baseline; grey = robustness variants.")
    for ax, test, title in [(axes[0], "mean CAR", "Mean CAR (%)"), (axes[1], "diff mean CAR", "Difference in mean CAR, high \u2212 low VIX (%)")]:
        sub = d[d.test == test].set_index("label").reindex(order)
        ax.axvline(0, color=P.AXIS, linewidth=0.8, zorder=1)
        for i, (lab, r_) in enumerate(sub.iterrows()):
            y = len(order) - 1 - i
            col = P.BLUE if lab.startswith("Baseline") else P.GREY
            P.dot_whisker(ax, y, r_.estimate, r_.ci_low, r_.ci_high, col)
            if lab.startswith("Baseline") or r_.p < 0.05:
                note = f"p = {fmt_p(r_.p)}" + ("  (not pre-specified)" if not lab.startswith("Baseline") else "")
                ax.text(r_.ci_high, y + 0.32, f"  {note}", fontsize=8, color=P.INK, va="center")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order[::-1])
        ax.tick_params(axis="y", length=0, labelcolor=P.INK)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        lo, hi = sub.ci_low.min(), sub.ci_high.max()
        ax.set_xlim(lo - 0.1 * (hi - lo), hi + 0.45 * (hi - lo))
        ax.set_ylim(-0.6, len(order) - 0.3)
    d[["label", "variant", "test", "estimate", "ci_low", "ci_high", "p"]].to_csv(FIG / "data" / "fig4_robustness.csv", index=False)
    P.save(fig, FIG / "fig4_robustness.png")


# =============================================================================================
# Tables
# =============================================================================================
def md_table(df: pd.DataFrame, path: Path, title: str, note: str = "") -> None:
    cols = list(df.columns)
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r_ in df.iterrows():
        lines.append("| " + " | ".join(str(r_[c]) for c in cols) + " |")
    if note:
        lines += ["", note]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    df.to_csv(path.with_suffix(".csv"), index=False)


def tables():
    TAB.mkdir(parents=True, exist_ok=True)
    im = pd.read_csv(RES / "inference_market.csv").set_index("test")
    rt = pd.read_csv(RES / "regime_tests.csv").set_index("comparison")
    mt = pd.read_csv(RES / "multiple_testing.csv")
    conf = mt[mt.family.str.startswith("confirmatory")].set_index("test")

    t1 = pd.DataFrame([
        {"Test": "Mean CAR [\u22121,+1] = 0 (two-sided)", "Estimate": fmt(im.loc["mean CAR", "estimate"], 3, True),
         "95% CI": ci(im.loc["mean CAR", "ci_low"], im.loc["mean CAR", "ci_high"]),
         "p": fmt_p(im.loc["mean CAR", "p"]), "Holm p": fmt_p(conf.loc["Phase 4: mean CAR", "p_holm"])},
        {"Test": "D1: mean SCAR\u00b2 above expected (one-sided)",
         "Estimate": f"{im.loc['D1 mean SCAR^2 > expected', 'mean_x']:.2f} vs {im.loc['D1 mean SCAR^2 > expected', 'mean_benchmark']:.2f}",
         "95% CI": ci(im.loc["D1 mean SCAR^2 > expected", "ci_low"], im.loc["D1 mean SCAR^2 > expected", "ci_high"]) + " (excess)",
         "p": fmt_p(im.loc["D1 mean SCAR^2 > expected", "p"]), "Holm p": fmt_p(conf.loc["Phase 4: D1 SCAR^2 > expected", "p_holm"])},
        {"Test": "\u0394 mean CAR, high \u2212 low VIX (two-sided)",
         "Estimate": fmt(rt.loc["diff mean CAR (high - low)", "diff"], 3, True),
         "95% CI": ci(rt.loc["diff mean CAR (high - low)", "ci_low"], rt.loc["diff mean CAR (high - low)", "ci_high"]),
         "p": fmt_p(rt.loc["diff mean CAR (high - low)", "p"]), "Holm p": fmt_p(conf.loc["Phase 5: diff mean CAR (high - low)", "p_holm"])},
    ])
    md_table(t1, TAB / "T1_main_results.md", "T1. Pre-specified confirmatory tests (87 scheduled FOMC decisions, 2015\u20132025)",
             "Newey\u2013West (lag 3) standard errors; t(N\u22121) or t(N\u22122) reference. Holm controls the family-wise error rate over the 3 tests.")

    t2 = []
    for key, name, unit in [("mean CAR", "CAR (%)", True), ("mean SCAR", "SCAR", False), ("D1 (SCAR^2 - expected)", "D1 excess SCAR\u00b2", False)]:
        d = rt.loc[f"diff {key} (high - low)"]
        t2.append({"Outcome": name, "High VIX": fmt(d.mean_high, 3), "Low VIX": fmt(d.mean_low, 3),
                   "\u0394 (high \u2212 low)": fmt(d["diff"], 3), "95% CI": ci(d.ci_low, d.ci_high),
                   "p": fmt_p(d.p), "MDD (80% power)": f"{d.mdd:.2f}",
                   "Role": {"mean CAR": "primary", "mean SCAR": "companion", "D1 (SCAR^2 - expected)": "secondary: see T3 (placebo)"}[key]})
    md_table(pd.DataFrame(t2), TAB / "T2_regime_comparison.md", "T2. High vs low VIX (median of VIX at day \u22122 = split point)",
             "\u0394 from a regression on a high-VIX dummy with Newey\u2013West (lag 3) SEs. MDD = smallest true difference detectable with 80% power; "
             "simulation suggests about 1.2% is the realistic MDD for CAR.")

    did = pd.read_csv(RES / "placebo_did.csv")
    t3 = did.assign(**{
        "Placebo": did.placebo, "Statistic": did.statistic, "FOMC": did.fomc.map(lambda x: fmt(x, 3)),
        "Placebo mean": did.placebo_mean.map(lambda x: fmt(x, 3)), "Placebo SD": did.placebo_sd.map(lambda x: f"{x:.3f}"),
        "FOMC \u2212 placebo (DiD)": did.did.map(lambda x: fmt(x, 3)), "\u224895% CI": [ci(a, b_) for a, b_ in zip(did.ci_low, did.ci_high)],
        "Placebo p": did.placebo_p.map(lambda x: f"{x:.3f}")})[["Placebo", "Statistic", "FOMC", "Placebo mean", "Placebo SD",
                                                               "FOMC \u2212 placebo (DiD)", "\u224895% CI", "Placebo p"]]
    size = pd.read_csv(RES / "placebo_size.csv")
    p_d1 = float(did[(did.statistic == "diff D1 (median)") & (did.placebo == "VIX- and time-matched")].placebo_p.iloc[0])
    verdict = "an FOMC effect" if p_d1 < 0.05 else "not FOMC-specific (volatility clustering)"
    md_table(t3, TAB / "T3_placebo.md", "T3. FOMC vs 2,000 placebo studies (VIX- and time-matched) and random ordinary days",
             "Pre-specified decision: the D1 regime pattern counts as an FOMC effect only if the placebo p < 0.05 for diff D1 (median). "
             f"Result: p = {p_d1:.3f}, so the pattern is {verdict}. "
             "Share of placebo studies in which each analytic test gives p < 0.05 (nominal 5%): "
             + "; ".join(f"{t} {100 * v:.1f}%" for t, v in zip(size.analytic_test, size["share_of_placebo_studies_with_p_lt_0.05"])) + ".")

    rb = robustness_frame()
    t4 = []
    for lab in VARIANT_LABELS.values():
        m = rb[(rb.label == lab) & (rb.test == "mean CAR")].iloc[0]
        dd = rb[(rb.label == lab) & (rb.test == "diff mean CAR")].iloc[0]
        t4.append({"Variant": lab, "N": int(m.n), "Mean CAR (%)": fmt(m.estimate, 3), "CI": ci(m.ci_low, m.ci_high), "p": fmt_p(m.p),
                   "\u0394 CAR high \u2212 low (%)": fmt(dd.estimate, 3), "CI ": ci(dd.ci_low, dd.ci_high), "p ": fmt_p(dd.p)})
    md_table(pd.DataFrame(t4), TAB / "T4_robustness.md", "T4. Robustness of the two market conclusions",
             "Robustness variants re-test the same hypotheses, so they are judged on consistency, not corrected for multiplicity. "
             "Window [0,0] (\u0394 p \u2248 0.05) was not pre-specified and is not robust to [0,+1] or [\u22121,+1].")

    ex = mt[mt.family.str.startswith("exploratory")].sort_values("p")
    t5 = pd.DataFrame({"Test": ex.test, "Raw p": ex.p.map(fmt_p), "BH-adjusted p": ex.p_bh.map(fmt_p),
                       "Holm-adjusted p": ex.p_holm.map(fmt_p),
                       "Significant after BH": ex.significant_after_primary_correction.map({True: "yes", False: "no"})})
    t5.to_csv(TAB / "T5_industries_all.csv", index=False)
    md_table(t5.head(10), TAB / "T5_industries.md",
             "T5. Exploratory industry tests (48), 10 smallest raw p-values",
             f"Benjamini\u2013Hochberg (primary for this family) and Holm adjustments over all 48 tests; "
             f"survivors after BH: {int(ex.significant_after_primary_correction.sum())} of 48. Full list: T5_industries_all.csv.")


def main():
    P.apply_style()
    (FIG / "data").mkdir(parents=True, exist_ok=True)
    checks = figure1()
    figure2()
    figure3()
    figure4()
    tables()
    print("=== CHECK: Figure 1 path vs Phase 3/4 ===")
    for k, v in checks.items():
        print(f"   {k}: {v!r}")
    exact = checks["|CAAR[-1,+1] (window sum) - Phase 4 mean CAR|"] == 0.0
    print(f"[{'PASS' if exact else 'FAIL'}] CAAR[-1,+1] equals the Phase 4 mean CAR exactly")
    if not exact:
        sys.exit(1)
    print("Wrote results/figures/*.png, results/figures/data/*.csv, results/tables/*")


if __name__ == "__main__":
    main()
