# Do stock markets react differently to the Fed when they are already nervous?

An event study of US equity reactions to FOMC interest-rate decisions in high- and low-volatility regimes, 2015–2025.

**Author:** `<your name>` · **Language:** Python 3.13 · **Reproduce:** `python scripts/run_all.py` (about 45 seconds)

---

## Key findings

Data: 87 scheduled FOMC decisions from 2015 to 2025, the US market excess return (Fama–French Mkt-RF), and the VIX measured two trading days before each decision.

- **No detectable average reaction.** The mean 3-day cumulative abnormal return (CAR) over days −1 to +1 is **−0.085%** (95% CI **[−0.40%, +0.23%]**, p = 0.60).
- **No detectable difference between regimes.** High-VIX decisions minus low-VIX decisions: **+0.23 percentage points** (95% CI **[−0.51, +0.97]**, p = 0.54). The sign of this difference even changes across reasonable ways of defining "high VIX".
- **A volatility pattern that looked like a Fed effect isn't one.** FOMC windows in high-VIX regimes did show larger squared reactions than expected (p = 0.068; **p = 0.004** under one regime definition). A **VIX-matched placebo test** shows that ordinary non-FOMC days produce the same pattern (placebo p = **0.72**). It is **volatility clustering, not the Fed**.
- **The textbook test would have been fooled.** On placebo studies, where there is by construction no Fed effect, the standard t-test for that pattern "finds" an effect **30.6%** of the time instead of the nominal 5%. The study's primary tests behave correctly on the same check (1.0–5.5%).

![Figure 3: FOMC vs 2,000 VIX-matched placebo studies](results/figures/fig3_placebo.png)

*Figure 3.* **A, B:** the FOMC value (blue) sits inside the distribution of 2,000 placebo studies built from look-alike ordinary days (grey). **C:** how often each analytic test declares an effect on placebo studies. Only the test for the regime difference in squared reactions (Δ D1) is badly miscalibrated.

**In one sentence:** with 87 events, there is no evidence that the market's reaction to the Fed depends on its pre-meeting volatility regime. The study can rule out regime differences larger than about 1 percentage point, but not smaller ones.

---

## Research question

Do US equity markets react differently to FOMC interest-rate decisions depending on the market's volatility regime (high vs low VIX) just before the decision?

Why it is interesting: policymakers and investors often argue that central-bank news "matters more" when markets are stressed. If true, the size of a policy reaction would depend on the state of the market, not only on the policy itself. This project tests that claim with a transparent, pre-specified design, and it treats a null result as a result.

## Data

| Source | Series | Used for | Period |
|---|---|---|---|
| [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Daily Fama–French factors: `Mkt-RF`, `RF` | Market excess return | 2013–2025 (2010–2025 for the extension) |
| Kenneth R. French Data Library | 12 industry portfolios, daily, value-weighted | Secondary (industry) analysis | 2013–2025 |
| [FRED](https://fred.stlouisfed.org/series/VIXCLS) (fallback: [Cboe](https://www.cboe.com/tradable_products/vix/vix_historical_data/)) | `VIXCLS`, Cboe VIX daily close | Volatility regime | 2013–2025 (2010–2025 for the extension) |
| [Federal Reserve Board](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) | FOMC meeting calendars | Event dates | 2010–2025 |

- **Events.** 87 **scheduled** FOMC decisions from 2015 to 2025, including meetings where rates were left unchanged.
- **Excluded from the main analysis:** the 2 emergency cuts of March 2020. Their timing responded to the market crash, so their returns mix the Fed's decision with the crisis that prompted it. They are included in a sensitivity check.
- **How the dates were verified.** Every date was checked against the Fed's calendar pages *and* against the existence of that day's official policy-statement press release. Dates one day off return "not found", so this check really does distinguish correct dates from wrong ones.
- Details are in [data/README.md](data/README.md). Raw market data are **not redistributed**; the code downloads them.

## Method in brief

Every choice is explained step by step, with worked examples, in **[docs/methodology.md](docs/methodology.md)**.

1. **Event day and windows.**
   - Day 0 is the decision date. The statement is released at 2:00 pm ET, while markets are open.
   - The **event window is days [−1, +1]**.
   - The **estimation window is days [−250, −30]**, which is about a year of "normal" days. The trading days around every other FOMC decision are removed from it, leaving 196–203 clean days per event.
2. **Normal returns and abnormal returns.**
   - Main analysis: a **constant-mean model** on the market excess return. AR = Mkt-RF − μ̂, and the CAR is the sum of ARs over the window. A market model can't be used here, because regressing the market on itself is degenerate (β = 1, so every AR = 0).
   - Secondary analysis: a **market model** fitted by OLS on each of 12 industries, with excess returns on both sides.
3. **Standardized CAR (SCAR).** Each CAR is divided by its own noise level, so a −2% move in a calm year and in a turbulent year aren't treated as equally surprising. The variance includes the error from estimating the normal-return model.
4. **Inference.** Means are tested with **Newey–West (HAC) standard errors**, which allow for unequal noise across events and for correlation between neighbouring meetings.
5. **Dispersion tests.** Reactions of opposite sign cancel in an average, so the study also tests whether FOMC days move the market *more than usual*, in either direction. **D1** compares mean SCAR² with its expected value under no effect (about 1.01).
6. **Volatility regimes.**
   - Each event is classified as high or low VIX using **VIX at the close of day −2**. Same-day VIX changes and market returns have a correlation of −0.79, so VIX at day −1 or day 0 would already contain the outcome being measured (look-ahead bias).
   - Main rule: a median split. Four alternative rules and a continuous version serve as robustness checks.
   - Regime differences are tested with a regression on a high-VIX dummy, using Newey–West standard errors.
7. **Placebo difference-in-differences.** Each FOMC event is matched to 10 non-FOMC days with similar VIX within ±6 months. 2,000 placebo studies go through the identical pipeline. The difference-in-differences (FOMC high − low) − (placebo high − low) removes whatever is true of volatile days in general.
8. **Multiple testing.** Holm for the 3 confirmatory market tests; Benjamini–Hochberg for the 48 exploratory industry tests.
9. **Pre-specification.** The primary tests (mean CAR and D1, then the regime difference in mean CAR) and the placebo decision rule were fixed *before* their results were seen.
10. **Verification.**
    - Known-answer tests.
    - Every hand-coded estimator cross-checked against `statsmodels`.
    - Size and power simulations.
    - A rerun of the full pipeline that reproduces every committed result byte for byte.

## Results

### 1. Confirmatory tests

| Test | Estimate | 95% CI | p | Holm p |
|---|---|---|---|---|
| Mean CAR [−1,+1] = 0 (two-sided) | −0.085% | [−0.40, +0.23] | 0.595 | 1.000 |
| D1: mean SCAR² above expected (one-sided) | 1.20 vs 1.01 | [−0.31, +0.70] (excess) | 0.225 | 0.675 |
| Δ mean CAR, high − low VIX (two-sided) | +0.231% | [−0.51, +0.97] | 0.536 | 1.000 |

The Holm adjustment covers these three tests. All tables are in [results/tables/](results/tables/).

### 2. No visible reaction path, in either regime

![Figure 1: cumulative average abnormal return, days −5 to +5](results/figures/fig1_car_path.png)

The average cumulative abnormal return stays close to zero, and its 95% band contains zero on every day. Days outside [−1, +1] are shown as descriptive context only. There is no visible pre-FOMC drift: the mean AR on day −1 is +0.06%.

### 3. High vs low VIX

![Figure 2: regime means and their difference with 95% CIs](results/figures/fig2_regimes.png)

- **The split.** The median VIX at day −2 is **16.39**, giving 43 high-VIX events (mean VIX 22.8) and 44 low-VIX events (mean 13.7).
- **The result.** The difference in mean CAR is +0.23% (p = 0.54), and in mean SCAR +0.19 (p = 0.37).
- **What the grey zone means.** It marks differences too small for this study to detect with 80% power (±1.05%; about ±1.2% by simulation). The confidence interval sits across zero and inside that zone. In plain words: **no difference found, and differences smaller than about 1 point can't be excluded.**

### 4. The volatility pattern is volatility clustering

| Statistic | FOMC | Placebo mean | FOMC − placebo (DiD) | Placebo p |
|---|---|---|---|---|
| Δ D1, high − low (median rule, pre-specified) | 0.79 | 0.54 | +0.25 | **0.72** |
| Δ D1, trailing-median rule | 1.25 | 1.52 | −0.27 | 0.77 |
| Mean CAR | −0.085 | +0.025 | −0.11 | 0.52 |
| Δ mean CAR, high − low | +0.23 | +0.20 | +0.03 | 0.92 |

- **On ordinary days the same pattern appears.** Across 1,768 non-FOMC days, the average SCAR² is **1.86 when VIX is above 16.39 and 0.69 when it is below**.
- **Why.** σ̂ comes from a window that ends six weeks earlier. When VIX is high, volatility has usually risen since then, so SCAR² is inflated on *any* day, with or without the Fed.
- **Why this matters.** The analytic t-test for the regime difference in D1 had reported p = 0.068 (and 0.004 under the trailing rule), which looks like a finding. The placebo test shows it is an artefact of how volatile markets behave in general.

### 5. Robustness

![Figure 4: robustness forest plot](results/figures/fig4_robustness.png)

Both conclusions (no average reaction, no regime difference) hold across:
- alternative event windows: [0, 0], [0, +1] and [−1, −1];
- a zero-mean model;
- two ways of handling COVID-period estimation windows;
- including the emergency cuts (N = 89);
- **a longer 2012–2025 sample (N = 111)**: mean CAR −0.015%, p = 0.91; regime difference −0.015, p = 0.96.

**One exception, reported openly:** on the decision day alone ([0, 0]), high-VIX markets react +0.47 points more positively (p = 0.048). That window wasn't pre-specified, it's one of seven variants, and the effect disappears once day +1 is included. It's a hypothesis for future data, not a finding.

### 6. Industries (exploratory)

- **Model fits make economic sense:** utilities are the least market-sensitive (β ≈ 0.50) and consumer durables the most (β ≈ 1.42).
- **Before correction**, 4 of 48 industry tests had p < 0.05, against about 2.4 expected by chance. The smallest were the dispersion tests for banks (p = 0.008) and business equipment (p = 0.009).
- **After Benjamini–Hochberg correction, none survives** (the smallest adjusted p is 0.22).

## Limitations

- **Statistical power is the main limitation.** With 87 events, the smallest effects detectable with 80% power are about **0.6%** for the average reaction and about **1.2%** for the high-vs-low difference. A null result here means *no large effect*, not *no effect*. Economically meaningful differences of a few tenths of a percent could exist and go undetected.
- **Daily data mix news.** Close-to-close returns include everything else that happened that day: data releases, earnings, geopolitics. For example, the market fell 5.9% on 11 June 2020 (day +1 of that meeting), a day also dominated by fears of a second COVID wave.
- **There is no measure of the policy surprise.** Markets react to the *unexpected* part of a decision. Without a measure such as fed funds futures (Kuttner, 2001), hawkish and dovish surprises can cancel in the average even if each moves the market. The dispersion tests address this only partly.
- **This is association, not causation.** The regimes coincide with eras: 2020–2022 has 22 high-VIX events and 1 low. Those eras also differ in the policy cycle (cuts vs hikes) and in other ways, so a regime difference, had one been found, couldn't be attributed to VIX itself.
- **Design choices that could reasonably differ:**
  - The median threshold uses the full sample. It uses VIX levels only, never returns, and a real-time trailing rule gives the same conclusion.
  - The emergency cuts are excluded; including them doesn't change the conclusions.
  - The 2012–2014 extension events took place when rates were at zero, so those decisions concerned guidance and asset purchases rather than the rate itself.
- **Data vintages.** The French library revises history from time to time. The committed results use the December 2026 vintage, and `--download` fetches the current one.

## Future work

1. **Intraday data:** 30-minute windows around the 2:00 pm statement (Gürkaynak, Sack & Swanson, 2005), to separate the Fed's news from other news on the same day.
2. **Surprise measures** from fed funds or SOFR futures, interacted with VIX: does a *given surprise* move markets more when VIX is high?
3. **More events:** earlier decades, or other central banks (ECB, Bank of England), to raise power.
4. **An out-of-sample test of the day-0 hint.** Pre-register the [0, 0] regime hypothesis and test it on FOMC meetings from 2026 onward.

## How to reproduce

```bash
git clone <this repository>
cd monetary-policy-event-study
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_all.py --download   # first run: downloads data, then runs everything
python scripts/run_all.py              # later runs: reuses data/ (about 45 s)
```

- `run_all.py` runs steps 01 to 07 in order. Each step runs its own validation checks and stops the pipeline if any check fails.
- Tested with Python 3.13.1 and the exact versions in `requirements.txt`; `requirements-lock.txt` pins the full dependency tree.
- **VIX download routes.** FRED sometimes refuses automated requests; on 2026-12-19 it refused all of them. The code therefore tries three routes in order: FRED via pandas-datareader, FRED's direct CSV, and Cboe's own VIX history file. Cboe is the original source of FRED's `VIXCLS`, and its closes are identical on every day of the sample, so the saved file is byte for byte the same. Only if all three fail does the script stop and name the file to download by hand; see [data/README.md](data/README.md).

## Repository structure

```
data/                 raw data (downloaded; git-ignored) + README + curated fomc_dates.csv
docs/methodology.md   the statistics, step by step, with interview Q&A
notebooks/            walkthrough.ipynb: loads the results and shows the figures
results/              all outputs: CSVs per phase, figures/, tables/
scripts/              01_download_data.py ... 07_figures.py, run_all.py
src/                  reusable, documented functions:
  data.py             downloading and loading
  design.py           event and estimation windows
  abnormal.py         normal-return models, AR, CAR, variances, SCAR
  inference.py        Newey-West, mean tests, regression and difference tests
  regimes.py          VIX features and regime rules
  robustness.py       generic per-day pipeline for variants and placebos
  placebo.py          matching, placebo studies, difference-in-differences
  multiple_testing.py Holm and Benjamini-Hochberg
  validation.py       known-answer, cross-check and simulation checks
  plotting.py         shared figure style
```

## References

- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B*, 57(1).
- Boehmer, E., Musumeci, J., & Poulsen, A. (1991). Event-study methodology under conditions of event-induced variance. *Journal of Financial Economics*, 30(2).
- Brown, S., & Warner, J. (1985). Using daily stock returns: The case of event studies. *Journal of Financial Economics*, 14(1).
- Gürkaynak, R., Sack, B., & Swanson, E. (2005). Do actions speak louder than words? *International Journal of Central Banking*, 1(1).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2).
- Kuttner, K. (2001). Monetary policy surprises and interest rates. *Journal of Monetary Economics*, 47(3).
- Lucca, D., & Moench, E. (2015). The pre-FOMC announcement drift. *Journal of Finance*, 70(1).
- MacKinlay, A. C. (1997). Event studies in economics and finance. *Journal of Economic Literature*, 35(1).
- Newey, W., & West, K. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3).
- Newey, W., & West, K. (1994). Automatic lag selection in covariance matrix estimation. *Review of Economic Studies*, 61(4).
- Patell, J. (1976). Corporate forecasts of earnings per share and stock price behavior. *Journal of Accounting Research*, 14(2).

## Data credits and license

Market factors and industry portfolios: Kenneth R. French Data Library. VIX: Cboe Global Markets, via FRED (Federal Reserve Bank of St. Louis), or directly from Cboe as a fallback. FOMC dates: Board of Governors of the Federal Reserve System. Raw data are downloaded by the code and not included in this repository.

Code is released under the [MIT License](LICENSE).
