# Progress

| Phase | Status |
|---|---|
| 0: Foundation (venv, pinned requirements, folders, CLAUDE.md, .gitignore, git) | ✅ Done |
| 1: Data collection (FOMC dates, French factors + 12 industries, VIX) | ✅ Done (commit `d2c2ce0`) |
| 2: Event study design | ✅ Done (committed) |
| 3: Abnormal returns (Option A main, Option B secondary) | ✅ Done (committed) |
| 4: Statistical inference (Newey–West) | ✅ Done (committed) |
| 5: Volatility regime split | ✅ Done (committed) |
| 6: Robustness | ✅ Done (committed) |
| 7: Results and figures | ✅ Done (committed) |
| 8: Write-up | ✅ Done |

## Done so far
- **Phase 0:** Python 3.13.1 venv. Every package imports, pandas-datareader included (`setuptools`
  added). `wrapt` pinned to stable 2.5.2 in the lock file.
- **Phase 1:**
  - 87 scheduled FOMC decisions from 2015 to 2025, holds included, plus 2 emergency 2020 cuts
    flagged `in_baseline=0`. Checked against the Fed.
  - French daily factors, 12 value-weighted industries and VIX downloaded for 2013 to 2025.
  - Units checked: daily, percent, identical trading days.
- **Phase 2 (2026-12-19):**
  - Estimation window [-250, -30]. The [-1, +1] days around other FOMC decisions are removed,
    leaving 196 to 203 clean days per event.
  - Event window [-1, +1].
  - 8 scheduled 2014 meetings added as `pre_sample`, used only for cleaning and checked against
    the Fed.
  - Output: `results/event_design.csv`, from `scripts/02_design.py` and `src/design.py`.
  - Option A (constant-mean model on Mkt-RF) is the main analysis. Option B (market model on the
    12 industries, excess returns) is secondary.

- **Phase 3 (2026-12-19):** `src/abnormal.py`, `src/validation.py`, `scripts/03_abnormal_returns.py`.
  - Writes `results/ar_market.csv`, `car_market.csv`, `market_model_params.csv` and
    `car_industries.csv`.
  - All 6 checks pass: known-answer test, all 1,068 regressions match statsmodels,
    estimation-window ARs average 0, CAR = sum of ARs, simulated null SD(SCAR) about 1,
    no missing values.
  - Description only, no inference yet: mean CAR over 87 events = -0.085%, SD 2.02%, SD of SCAR = 1.10.

- **Phase 4 (2026-12-19):** `src/inference.py`, `scripts/04_inference.py`, plus new checks in
  `src/validation.py`. Writes `results/inference_*.csv`.
  - All 5 checks pass: hand-coded Newey–West matches statsmodels, expected SCAR moments,
    size about 5%, and power for both a mean effect and a dispersion effect.
  - Primary mean test: mean CAR = -0.085%, NW SE 0.160, t = -0.53, p = 0.60, 95% CI [-0.40%, +0.23%].
    No detectable average effect.
  - Primary dispersion test D1: mean SCAR^2 = 1.20 vs 1.01 expected (variance ratio 1.19,
    CI 0.69 to 1.70), p = 0.23. Dropping 2022-03-16 alone takes t from 0.76 to 0.15.
  - The conclusion is the same for naive SE and NW lags 0 to 6, and no single event changes it.
  - Industries: 4 of 36 unadjusted p < 0.05, all D1 (Money, BusEq, Enrgy, Hlth); about 1.8
    expected by chance. Phase 6 applies the correction.
  - Simulation caveats:
    - the NW lag-3 mean test slightly over-rejects (6.4% size);
    - D1 and D2 are conservative with fat tails (2.0% and 1.4% size);
    - power to detect a variance ratio of 1.21 (SD x1.10) is only about 26%.

- **Phase 5 (2026-12-19):** `src/regimes.py`, `scripts/05_regimes.py`, `hac_regression` and
  `difference_test` in `src/inference.py`. Writes `results/regime_*.csv`.
  - All 4 checks pass:
    - hand-coded regression NW matches statsmodels;
    - the dummy coefficient equals the difference in means;
    - size 5.3%, 6.0% and 5.7%;
    - power at the estimated MDD is 0.67, which only just passes. The NW SE in our data is smaller
      than an independence-based SE, so the realistic MDD is about 1.2%, not 1.05%.
  - Classification: median VIX(-2) = 16.39, giving 43 high and 44 low. Regimes cluster by era:
    2020–2022 has 22 high and 1 low; 2017 has 0 high and 8 low.
  - PRIMARY, diff mean CAR (high - low): +0.23%, 95% CI [-0.51%, +0.97%], p = 0.54. No detectable
    difference, and the sign changes across threshold rules.
  - Companion, diff mean SCAR: +0.19, p = 0.37.
  - Secondary, diff D1: +0.79, p = 0.068. It is significant under the trailing (p = 0.004), avg5
    and continuous rules. NOT interpreted yet: this is the pattern volatility clustering alone
    would produce. The Phase 6 VIX-matched placebo decides.
  - Industries: 0 of 12 unadjusted p < 0.05.

- **Phase 6 (2026-12-19):** `src/robustness.py`, `src/placebo.py`, `src/multiple_testing.py`,
  `scripts/06_robustness.py` and `scripts/01b_download_extended.py`. Writes `results/placebo_*.csv`,
  `robustness_*.csv` and `multiple_testing.csv`.
  - All checks pass: the placebo pipeline reproduces Phase 3 exactly; eligibility (1,768 days, at
    least 6 days from any FOMC decision); matching (mean VIX gap 0.30); hand-coded Holm and BH match
    statsmodels; the extended design has 111 events; the 2011–2013 dates were verified against the
    Fed. Vintage check: identical.
  - **D1 decision (pre-specified):** DiD = 0.25, placebo p = 0.72, so the D1 regime pattern is
    volatility clustering, not an FOMC effect. Ordinary days: E[SCAR^2] = 1.86 (high VIX) vs 0.69 (low).
  - The analytic diff-D1 t-test rejects in 30.6% of placebo studies, so it is invalid on real data.
    The other analytic tests have size between 1% and 5.5%.
  - Primary results unchanged in every variant and on the 2012–2025 extension (N=111).
  - One exception: window [0,0] gives diff mean CAR = +0.47%, p = 0.048 (diff SCAR p = 0.031). It is
    not pre-specified and not robust to the other windows.
  - Multiple testing: 0 of 3 confirmatory tests survive Holm, and 0 of 48 exploratory tests survive
    BH (smallest BH-adjusted p = 0.22).

- **Phase 7 (2026-12-19):** `src/plotting.py`, `scripts/07_figures.py`, `scripts/run_all.py`.
  - Figures: fig1 CAR path; fig2 regimes with CIs and the MDD zone; fig3 placebo (the key figure);
    fig4 robustness forest plot. The data behind each figure is in `results/figures/data/`.
  - Tables T1–T5 in `results/tables/`, as Markdown and CSV.
  - Checks:
    - The colour validator passes for blue/orange on white. Orange's contrast is 2.88:1, so every
      orange series is labelled directly.
    - Figure 1's CAAR over [-1,+1] equals the Phase 4 mean CAR exactly (-0.08525107107102745).
    - Every PNG was inspected, and the overlaps found were fixed.
    - `run_all.py` reruns 02 to 07 in about 43 s, and every committed result reproduces exactly.

- **Phase 8 (2026-12-19):** `README.md`, `docs/methodology.md`, `notebooks/walkthrough.ipynb`, `LICENSE` (MIT).
  - README leads with the findings and Figure 3. The author line is a `<your name>` placeholder,
    and so is the LICENSE copyright line.
  - methodology.md is the teaching document: 18 sections and 21 interview questions with model answers.
  - Accuracy checks:
    1. Number audit: 82 key numbers recomputed from `results/` and `data/`, and all match. Fixes made:
       - noise table now uses σ = 1.16 (2015–2025), not 1.10 (2013–2025);
       - placebo mean CAR is +0.025;
       - rejection rates are quoted exactly (6.35%, 3.55%).
    2. Links: 26 relative links and anchors, 0 broken. External: the French library and Fed pages
       return 200; FRED blocks automated clients.
    3. Clean clone + fresh venv + `pip install -r requirements.txt` + full pipeline:
       - all built-in checks pass;
       - all 42 committed result files reproduce byte for byte;
       - the French data re-downloaded today are byte-identical to the committed vintage;
       - FRED returned 403 to both automatic VIX routes on 2026-12-19, so VIX used the documented
         manual fallback (a copy of `data/VIXCLS*.csv`).
    4. Read-through for README readers and for interview use. Q9 wording was fixed.

- **Follow-up (2026-12-19): Cboe VIX fallback.** `src/data.py` now tries VIX routes in order:
  FRED via pandas-datareader, then FRED's direct CSV, then Cboe's `VIX_History.csv`
  (`_download_cboe_vix`, placed on FRED's weekday calendar). It prints the route used.
  - Before wiring it in: Cboe's CLOSE equalled the committed VIXCLS on every day of 2010-07..2025-12
    (largest difference 0, same holidays). The Cboe route's saved files are byte-identical to the
    committed ones.
  - Clean clone + fresh venv + `run_all.py --download`: the whole pipeline ran with no manual step,
    and all 42 result files reproduce byte for byte.
    - FRED was intermittent: the main VIX file came via FRED's CSV route, the extended one via Cboe.
    - FRED's CSV route omits the empty 2013-01-01 holiday row: 3,391 vs 3,392 rows, all values equal.
      This is pre-existing behaviour with no effect on any result, and it was left unchanged.

## Project status: complete (Phases 0–8 + Cboe VIX fallback)

To rebuild everything: `.venv\Scripts\python.exe scripts\run_all.py` (add `--download` to refresh the data).
