# CLAUDE.md: Monetary Policy Event Study

## Project goal
A rigorous, reproducible event study for a data science / statistics portfolio.

**Research question:** Do US equity markets react differently to FOMC interest-rate
decisions depending on the market's volatility regime (high vs low VIX) just before
the decision?

The owner comes from business administration and is preparing for graduate
data science / statistics interviews. They must be able to **understand and defend every
statistical choice** in this project.

## Rules for working on this project (always follow)
1. **Always explain the statistics.** Before writing code for any statistical step, explain
   in plain language what it does and why: step by step, with short examples, for someone
   with strong intuition but limited formal math. After running it, explain what the results
   mean and what they do **not** mean.
2. **Work in phases, strictly in order.** For each phase: explain → wait for "approved" →
   implement → show and interpret the results → stop and wait for approval. End each phase with
   a one-line reminder of the next phase.
3. **Never fabricate data or numbers.** If a source can't be downloaded, say so clearly and
   give a manual-download fallback naming the exact file to place in `data/`.
4. **Keep code modular.** Reusable, documented functions go in `src/`; analysis goes in
   `notebooks/` or scripts. Each statistical step should live in exactly one function.
5. **Reproducible from a single command.** Pinned dependencies; no hidden manual steps.
6. **Avoid look-ahead bias.** Any information used to classify or model an event must be
   available *before* the event.

## Phases
0. Foundation (environment, structure): done
1. Data collection (done): FOMC dates (~2015–2025), Fama–French daily Mkt-RF & RF, VIX (FRED VIXCLS)
2. Event study design (done): estimation window [-250, -30] (cleaned), event window [-1, +1]
3. Abnormal returns (done): Option A constant-mean on Mkt-RF; Option B market model on 12 industries; AR, CAR, Var(CAR), SCAR
4. Statistical inference (done): mean CAR / SCAR and dispersion tests D1 (SCAR^2), D2 (|SCAR|), Newey–West lag 3; primary = mean CAR and D1
5. Volatility regime split (done): VIX at day -2, median split (16.39); primary = diff mean CAR; diff D1 awaits Phase 6 VIX-matched placebo
6. Robustness (done): VIX-matched placebo DiD (D1 regime pattern = volatility clustering, p=0.72), windows, zero-mean, COVID, emergency cuts, 2012 extension, Holm/BH (0 survivors)
7. Results and figures (done): 4 figures in results/figures/, tables T1-T5 in results/tables/, one-command run_all.py
8. Write-up (done): README.md (findings first, Figure 3), docs/methodology.md (teaching doc + 21 interview Q&A), notebooks/walkthrough.ipynb, MIT LICENSE; clean-clone reproduction byte-identical ; VIX download routes: FRED (datareader) -> FRED CSV -> Cboe VIX_History.csv (identical values, verified), so run_all.py --download works end to end

## Design decisions and notes (carry these forward)
- **Events.** 87 scheduled FOMC decisions from 2015 to 2025, holds included. The 2 emergency cuts
  of 2020 are in `data/fomc_dates.csv` with `in_baseline=0`, for a Phase 6 sensitivity check.
- **Day 0** = decision date (statement released 2:00 pm ET, during trading hours). If the
  decision date is not a trading day (2020-03-15, a Sunday), day 0 is the next trading day.
- **Windows (Phase 2, `src/design.py`).** All windows are in trading days on the French calendar.
  - Estimation window: [-250, -30], 221 days. The [-1, +1] days around every OTHER FOMC decision
    are removed, leaving 196 to 203 clean days per event.
  - Event window: [-1, +1].
  - The 8 scheduled 2014 meetings are in `fomc_dates.csv` as `type=pre_sample`, used only for this
    cleaning and never as events.
  - 7 baseline events (2020-04-29 to 2021-01-27) have the COVID crash period in their estimation
    window. They are kept and flagged (`est_contains_covid_crash`); Phase 6 tests their influence.
- **Phase 5 timing rule:** the event window starts at day -1, so the regime-classifying VIX must
  be measured at **day -2 or earlier** (no look-ahead).
- **Phase 6 checklist so far:**
  - alternative windows [0,0], [0,+1], [-1,-1];
  - a zero-mean version of Option A (AR = Mkt-RF);
  - excluding or shortening for the COVID-affected windows;
  - including the 2 emergency cuts;
  - extending the sample back to 2012;
  - a multiple-testing correction for the 12 industries in Option B.
- **Future work (README limitations, not in this version):**
  - intraday data with tight windows around 2:00 pm;
  - the size and direction of the policy surprise from fed funds futures (Kuttner 2001).
- **Main analysis (Option A):** constant-mean model on the aggregate market. A market model on the
  market itself is degenerate (beta = 1, AR = 0).
- **Secondary analysis (Option B):** market model on the 12 French industry portfolios
  (value-weighted). Use **excess returns on both sides**: (industry − RF) regressed on Mkt-RF.
  Phase 1 confirmed both files are daily, in percent, on identical trading days.
- **Small sample:** about 87 events, about 40 per volatility regime. The README must flag this
  honestly (low power, wide confidence intervals).
- **Possible Phase 6 extension:** extend the sample to earlier years (e.g. 2012) as a robustness
  check. Do not change the main 2015–2025 range.

## Structure
```
data/        raw downloaded data (git-ignored except data/README.md)
scripts/     runnable pipeline steps (e.g. 01_download_data.py)
src/         reusable, documented functions (imported by notebooks/scripts)
notebooks/   exploration and explanation
results/     generated tables and figures
docs/        methodology notes (Phase 8)
```

## Environment
- Python 3.13.1, virtual environment in `.venv/`
- Setup (Windows):
  ```
  python -m venv .venv
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  ```
- `requirements.txt` pins direct dependencies; `requirements-lock.txt` pins the full tree.
- `setuptools` is included so `pandas-datareader` imports on Python ≥ 3.12 (verified in Phase 0:
  all packages import, including `pandas_datareader.data` and `pandas_datareader.famafrench`).
- Fallback if pandas-datareader can't reach a source: download FRED / Kenneth French data
  directly as CSV/ZIP files.
