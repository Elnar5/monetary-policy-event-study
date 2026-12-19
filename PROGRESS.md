# Progress

| Phase | Status |
|---|---|
| 0: Foundation (venv, pinned requirements, folders, CLAUDE.md, .gitignore, git) | ✅ Done |
| 1: Data collection (FOMC dates, French factors + 12 industries, VIX) | ✅ Done (commit `d2c2ce0`) |
| 2: Event study design | ✅ Done (committed) |
| 3: Abnormal returns (Option A main, Option B secondary) | ✅ Done (committed) |
| 4: Statistical inference (Newey–West) | ✅ Done (committed) |
| 5: Volatility regime split | ✅ Done (committed) |
| 6: Robustness | ⏭️ **Next** |
| 7: Results and figures | Not started |
| 8: Write-up | Not started |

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

## Start of next session: Phase 6
Explain the plan, then wait for "approved":
- Placebo dates: random non-FOMC days through the same pipeline, including a VIX-matched placebo
  difference-in-differences for the regime contrast (especially D1).
- Alternative event windows [0,0], [0,+1] and [-1,-1]; the zero-mean model; including the
  emergency cuts; the COVID-window sensitivity; extending the sample back to 2012.
- Multiple-testing corrections: Holm and Benjamini–Hochberg for the industry tests and the
  family of regime tests.

To rebuild: run scripts 01 to 05 in order (with `.venv\Scripts\python.exe`).
