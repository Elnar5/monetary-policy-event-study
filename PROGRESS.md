# Progress

| Phase | Status |
|---|---|
| 0: Foundation (venv, pinned requirements, folders, CLAUDE.md, .gitignore, git) | ✅ Done |
| 1: Data collection (FOMC dates, French factors + 12 industries, VIX) | ✅ Done (commit `d2c2ce0`) |
| 2: Event study design | ✅ Done (committed) |
| 3: Abnormal returns (Option A main, Option B secondary) | ⏭️ **Next** |
| 4: Statistical inference (Newey–West) | Not started |
| 5: Volatility regime split | Not started |
| 6: Robustness | Not started |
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

## Start of next session: Phase 3
Explain the plan, then wait for "approved":
- **Option A:** mu-hat and sigma-hat per event, AR = Mkt-RF − mu-hat, CAR over [-1, +1].
- **Option B:** alpha-hat and beta-hat per industry per event, then AR and CAR.
- Why an AR is not just the raw return.

To rebuild: run `scripts/01_download_data.py`, then `scripts/02_design.py` (with `.venv\Scripts\python.exe`).
