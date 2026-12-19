# Methodology: every statistical choice, step by step

This document explains how the study works and **why** each choice was made, in plain language, using the project's own numbers as examples. It is written for interview preparation. Each section follows the same pattern:

> **Idea** (plain words) → **Formula** → **Our numbers** → **What it does NOT tell you** → **How to say it in an interview**

Numbers quoted here come from the files in `results/`. Section 16 contains about 20 practice questions with model answers.

---

## Contents

0. [The 60-second version](#0-the-60-second-version)
1. [What an event study is](#1-what-an-event-study-is)
2. [Defining the event](#2-defining-the-event)
3. [Estimation and event windows](#3-estimation-and-event-windows)
4. [Normal-return models](#4-normal-return-models)
5. [The variance of a CAR, and the standardized CAR](#5-the-variance-of-a-car-and-the-standardized-car)
6. [Hypothesis-testing toolkit: SE, t, p, CI, power](#6-hypothesis-testing-toolkit-se-t-p-ci-power)
7. [Newey–West (HAC) standard errors](#7-neweywest-hac-standard-errors)
8. [Mean tests: CAR and SCAR](#8-mean-tests-car-and-scar)
9. [Dispersion tests: D1 and D2](#9-dispersion-tests-d1-and-d2)
10. [Volatility regimes and look-ahead bias](#10-volatility-regimes-and-look-ahead-bias)
11. [The placebo difference-in-differences](#11-the-placebo-difference-in-differences)
12. [Multiple testing: Holm and Benjamini–Hochberg](#12-multiple-testing-holm-and-benjaminihochberg)
13. [Researcher degrees of freedom and pre-specification](#13-researcher-degrees-of-freedom-and-pre-specification)
14. [How we know the code is right](#14-how-we-know-the-code-is-right)
15. [Limitations and causality](#15-limitations-and-causality)
16. [Interview practice: questions and model answers](#16-interview-practice-questions-and-model-answers)
17. [Glossary](#17-glossary)

---

## 0. The 60-second version

> "I asked whether US stocks react differently to Fed rate decisions when the market is already nervous, meaning a high VIX just before the meeting. I used 87 scheduled FOMC decisions from 2015 to 2025. For each one I measured the market's *abnormal* return over the three days around the decision, meaning the return beyond what would normally be expected.
>
> Pooled, there is no detectable average reaction: −0.09%, with a confidence interval of −0.40 to +0.23. The high-versus-low-VIX difference is also not detectable: +0.23 points, confidence interval −0.51 to +0.97.
>
> One thing *did* look like a finding: high-VIX FOMC days seemed unusually volatile. So I built a placebo test. I matched every FOMC day to ordinary days with the same VIX level and ran 2,000 placebo studies through the identical pipeline. Ordinary days show the same pattern, so it was volatility clustering, not the Fed. That placebo also revealed that the textbook test for that pattern has a 31% false-positive rate on real data, instead of 5%.
>
> The honest conclusion: no evidence of a regime effect, and with 87 events I can rule out differences larger than about one percentage point but not smaller ones."

---

## 1. What an event study is

**Idea.** On any day, a return has two parts:

$$\text{raw return} = \underbrace{\text{normal return}}_{\text{would have happened anyway}} + \underbrace{\text{abnormal return}}_{\text{caused by the event}}$$

An event study estimates the normal part from a "quiet" period, subtracts it around the event, and asks whether what remains (the **abnormal return**, AR) is different from zero on average.

$$AR_t = R_t - \widehat{\text{normal}}_t \qquad\qquad CAR = \sum_{t \in \text{window}} AR_t$$

The **cumulative abnormal return** (CAR) adds the ARs over the event window, because a reaction can be spread over several days.

**Our numbers: why AR ≠ raw return.** Over the 87 events, the average raw 3-day excess return is **+0.050%**, but the average CAR is **−0.085%**. The sign flips. The estimated normal return μ̂ averages 0.045% per day across events, about 0.135% over three days. The raw number looked positive mostly because markets rise on *any* three days. For some events the adjustment is much larger: the estimated normal return μ̂ reaches 0.30% per day when the estimation window contains the 2020 rebound.

**What it does NOT tell you.** An abnormal return is defined relative to a *model* of normal returns. If the model is wrong, the AR is wrong. This is why model choice (§4) and the placebo check (§11) matter.

**Interview line.** *"An abnormal return is the part of the return that the normal-return model doesn't explain. Subtracting the normal part removes the drift and market-wide moves that would have happened anyway, so what remains can be attributed to the event."*

---

## 2. Defining the event

**Scheduled meetings only.** Scheduled FOMC meetings are announced about a year in advance, so their *timing* doesn't depend on current market conditions (it is "exogenous"). The two **emergency cuts** of March 2020 happened *because* markets were crashing. Including them would:

1. **mix the Fed with the crisis.** On 3 March 2020 the day-0 market excess return was −2.8%, but the days around it were +4.3% and +4.0%;
2. **bias the regime comparison.** Emergency cuts occur only at extreme VIX, here 40 and 75, so they would all fall into the high-VIX group;
3. **create overlapping windows.** The two cuts are only 9 trading days apart.

This is **selection bias**: the reason an observation enters the sample is related to the outcome. The emergency cuts are kept in the data file and tested in a sensitivity check (N = 89), which changes no conclusion.

**Holds are included.** A decision to leave rates unchanged is still a decision. Markets react to the *surprise*, and a hold when a cut was expected can move prices. Keeping only the meetings where rates changed would select on the outcome.

**Day 0.** The statement is released at 2:00 pm ET, while markets are open, so the close-to-close return on the decision date contains the first reaction.

**Verification.** All dates were checked against the Fed's calendars *and* against the existence of each date's official press release. Dates one day off return HTTP 404, so the check really does distinguish correct dates from wrong ones.

---

## 3. Estimation and event windows

All windows are counted in **trading days** relative to day 0.

```
 ...─[ ESTIMATION: days −250 … −30 ]── gap (−29 … −2, unused) ──[ EVENT: −1, 0, +1 ]─...
```

### Estimation window [−250, −30]

This window is used to estimate the normal return μ̂ and the normal noise σ̂. Its length trades off two things:
- **Precision:** the standard error of an average of n days is σ/√n. With σ ≈ 1.16% (the daily SD of Mkt-RF, 2015–2025) and n = 221, that is **0.078%** per day. With n = 60 it would be 0.15%.
- **Relevance:** older data may describe a different market. About one year is the textbook compromise (MacKinlay, 1997).

> A fact worth knowing: the SE of μ̂ (0.078%) is *larger* than the average daily drift itself (0.049%, 2015–2025). One year of daily data can't pin down the market's normal return precisely. This isn't fatal, because over a 3-day window μ̂ contributes only about 0.15%, while the noise is about 2.0% (see the table below).

### The 30-day gap

Days −29 to −2 are not used, for two reasons:
1. **Anticipation can leak in.** Fed speeches, data releases and press stories shape expectations before a meeting. If those days counted as "normal", part of the reaction would be absorbed into the benchmark, biasing ARs toward zero.
2. **Independence.** The variance formulas in §5 assume the benchmark and the event-window returns come from separate days.

### Cleaning the estimation window

FOMC meetings are only about 30 trading days apart, so each estimation window contains about 7 *other* FOMC decisions. Their [−1, +1] days are removed, because FOMC days are not "normal" days. That leaves **196–203** clean days per event (median 200), which costs almost no precision. This required adding the 2014 meeting dates, used only for cleaning, because the 2015 estimation windows reach back into 2014.

### Event window [−1, +1]

- **Day −1** catches pre-announcement drift (Lucca & Moench, 2015) or leakage.
- **Day 0** contains the 2:00 pm statement.
- **Day +1** catches the reaction that spills over from the press conference, which runs close to the market close.

**The trade-off is signal versus noise.** Noise grows with the square root of the window length L (σ = 1.16% × √L):

| L (days) | 1 | 3 | 5 | 11 |
|---|---|---|---|---|
| Noise SD of the CAR | 1.16% | 2.00% | 2.59% | 3.84% |

Days that carry no signal only add noise. Robustness windows [0, 0], [0, +1] and [−1, −1] are reported in §13 and in Figure 4.

---

## 4. Normal-return models

### Why not the market model for the market?

The market model is $R = \alpha + \beta \cdot Mkt + \varepsilon$. If R *is* the market, then β = 1, α = 0, and every AR is exactly zero. The model is **degenerate**. So the main analysis uses the **constant-mean model**:

$$\hat\mu = \frac{1}{n}\sum_{t\in\text{est}} r_t, \qquad \hat\sigma^2 = \frac{1}{n-1}\sum_{t\in\text{est}} (r_t - \hat\mu)^2, \qquad AR_t = r_t - \hat\mu$$

with r = Mkt-RF, the market excess return. Brown & Warner (1985) found that this simple model performs about as well as more complex ones on daily data.

**Why divide by n − 1?** μ̂ was fitted to the same days, so the data sit slightly closer to μ̂ than to the true mean. Dividing by n − 1 corrects that understatement. This is Bessel's correction: one estimated parameter costs one degree of freedom.

### The market model for industries (secondary analysis)

For industry i, using **excess returns on both sides**:

$$y_t = R_{i,t} - RF_t = \alpha + \beta\,(Mkt\text{-}RF)_t + \varepsilon_t$$

The model is estimated by **OLS** (ordinary least squares, which minimizes the sum of squared vertical distances to the line):

$$\hat\beta = \frac{\text{Cov}(x,y)}{\text{Var}(x)}, \qquad \hat\alpha = \bar y - \hat\beta\,\bar x, \qquad \hat\sigma_\varepsilon^2 = \frac{\text{SSR}}{n-2}$$

The denominator is n − 2 because two parameters are estimated. **β** measures sensitivity: utilities move about **0.50%** per 1% market move, and consumer durables about **1.42%**.

**What Option B measures.** The β̂·x term removes the market's own move, including the market's FOMC reaction. An industry AR therefore means "this industry did better or worse *than its usual market sensitivity predicts*". That is a different question from "did the market react?".

**Example.** Banks have β ≈ 1.03. On a day the market falls 1%, the expected bank move is about −1.03%. If banks actually fall 2%, their AR is about −0.97%.

---

## 5. The variance of a CAR, and the standardized CAR

**Idea.** To judge whether a CAR is unusual, we need to know how large it would typically be *if the event had no effect*. There are two sources of noise:

1. **L days of ordinary noise:** L·σ².
2. **Error in the estimated normal return.** We subtract μ̂ on each of the L days, so its error counts L times, and its variance L² times: L²·σ²/n.

$$\text{Var}(CAR) = \sigma^2\left(L + \frac{L^2}{n}\right) \qquad (L=3,\ n\approx 200:\ \ 3 + 0.045)$$

Estimation error adds only about 1.5% to the variance, which is one more sign that the estimation window is long enough.

For the **market model**, the formula has an extra term for the error in α̂ and β̂. It grows when the event-window market moves are unusual, because a small error in β̂ multiplied by a −5% market day gives a large prediction error:

$$\text{Var}(CAR_i) = \sigma_\varepsilon^2\left[L + \mathbf 1' X^*(X'X)^{-1}X^{*\prime}\mathbf 1\right]$$

Here X is the estimation-window design matrix [1, x] and X* is the same for the event-window days.

### Standardized CAR (SCAR)

$$SCAR = \frac{CAR}{\sqrt{\widehat{\text{Var}}(CAR)}}$$

This measures each CAR in units of *its own* normal noise. **Example:**
- In 2020-06-10 the CAR was **−7.2%**, but σ̂ = 1.89 (a COVID-period window), so SCAR = **−2.19**.
- In 2022-03-16 the CAR was a smaller **+6.0%**, but σ̂ = 0.88, so SCAR = **+3.92**: the most unusual event in the sample.

**Exact distribution.** Under no effect and normal returns, the CAR is normal and independent of σ̂, so SCAR follows a **t-distribution** with ν = n − 1 degrees of freedom (n − 2 for the market model). That gives exact benchmarks for §9.

**Why standardize?** High-VIX events have noisier returns almost by definition. Comparing regimes on raw CARs alone could mistake "more noise" for "a stronger reaction". Reporting both CAR (interpretable, in %) and SCAR (comparable across noise levels) guards against this.

---

## 6. Hypothesis-testing toolkit: SE, t, p, CI, power

Every test in this project asks the same question: **is the average of some per-event number equal to the value expected under no effect?**

**Step 1. Standard error (SE).** How much would the *average* move if we drew a new sample?

$$SE = \frac{s}{\sqrt N} \qquad \text{e.g. } \frac{2.02}{\sqrt{87}} = 0.217\%$$

**Step 2. t-statistic.** Signal divided by noise:

$$t = \frac{\bar x - \text{benchmark}}{SE}$$

**Step 3. p-value.** *If the true effect were zero*, how often would noise alone give a |t| at least this large? We use the t-distribution with N − 1 degrees of freedom.

**Step 4. 95% confidence interval.** The estimate ± t₀.₉₇₅ × SE (about 1.99 × SE for N = 87). Over many repeated studies, 95% of intervals built this way would contain the true value.

### What these do NOT mean

- **A p-value is not "the probability that there is no effect".** It is the probability of data this extreme *assuming* there is no effect.
- **Not significant does not mean no effect.** It can mean "not enough data". Read the CI: ours for the regime difference, [−0.51, +0.97], includes economically meaningful values.
- **Significant does not mean important.** Always report the size of the effect and its CI.
- **A test is not a causal claim** (see §15).

### Power and the minimum detectable effect (MDE or MDD)

**Power** is the probability of detecting an effect of a given size, if that effect is real. For a two-sided 5% test with 80% power:

$$\text{MDE} \approx (t_{0.975} + t_{0.80})\times SE \approx 2.8 \times SE$$

| Comparison | SE | Smallest detectable effect |
|---|---|---|
| Mean CAR, 87 events | ≈ 0.22% | **≈ 0.6%** |
| Difference between regimes (43 vs 44) | 0.37% (NW) | **1.05% (≈ 1.2% realistic)** |

Simulation confirms both numbers. A true +0.6% effect is detected **83%** of the time. A true regime difference of 1.05% is detected only **67%** of the time, because the Newey–West SE in our data is somewhat optimistic (§7). So about 1.2% is the realistic MDD.

**Interview line.** *"My study can rule out large effects but not small ones. The confidence interval tells you which effect sizes remain plausible, so it is more informative than the p-value alone."*

---

## 7. Newey–West (HAC) standard errors

**Idea.** The simple SE assumes the 87 observations are **independent** and **equally noisy**. Neither is guaranteed:
- **H, heteroskedasticity (unequal noise).** σ̂ ranges from **0.48** to **2.03** across events.
- **AC, autocorrelation.** Events are ordered in time, and neighbouring meetings share market conditions. For example, all 8 meetings of 2022, the hiking cycle, were high-VIX events. Correlated observations carry *less* independent information than independent ones.

**What Newey–West does, step by step** (for the mean of a series x₁…x_N in time order):

1. Deviations: $u_t = x_t - \bar x$.
2. Autocovariances: $\hat\gamma_k = \frac1N \sum_t u_t u_{t-k}$ for k = 0 … lags.
3. The long-run variance, with **Bartlett weights** $w_k = 1 - \frac{k}{\text{lags}+1}$: $\;S = \hat\gamma_0 + 2\sum_{k} w_k\hat\gamma_k$. Near neighbours count more and distant ones less, which also guarantees S ≥ 0.
4. $\text{Var}(\bar x) = \frac{S}{N}\cdot\frac{N}{N-1}$, including a small-sample correction. With lags = 0 this is exactly the simple SE.

For regressions (used in §10), the same idea gives the "sandwich" formula: $(X'X)^{-1} S\, (X'X)^{-1}$, where S is built from $g_t = x_t u_t$.

**Choosing the lag.** Rule of thumb (Newey & West, 1994): $\lfloor 4 (N/100)^{2/9} \rfloor = 3$ for N = 87. Because the lag is a choice, every test is also reported with the simple SE and with lags 0, 1, 3 and 6. **No conclusion changes.**

**Our numbers.** For mean CAR, the simple SE is 0.217 and the Newey–West SE is **0.160**, which is *smaller*. That means neighbouring meetings' CARs are slightly **negatively** correlated, so a large move tends to be partly reversed at the next meeting. This is estimated from little data, which is exactly why several lags are shown.

**Honest caveat.** In small samples, Newey–West tends to *understate* uncertainty a little. Our size simulation shows the mean test rejecting **6.35%** of the time instead of 5%. The empirical placebo test (§11), which makes no such assumption, gives the same conclusions.

**Interview line.** *"I used Newey–West because my events have very different noise levels and are ordered in time, so neighbours can be correlated. It adds the covariances between nearby observations, down-weighted by distance. I report several lags to show the choice doesn't matter."*

---

## 8. Mean tests: CAR and SCAR

- **Mean CAR**, H₀: E[CAR] = 0, two-sided. This is the primary test. It is in percent, so easy to interpret, and it weights every event equally, which lets the noisy COVID-era events dominate the variance.
- **Mean SCAR**, H₀: E[SCAR] = 0. This is the companion test. Each event is weighted by how *surprising* it was relative to its own noise.

**BMP rather than Patell.** Patell (1976) assumes each SCAR has SD 1. Boehmer, Musumeci & Poulsen (1991) instead use the *actual* spread of SCARs across events. Ours have SD **1.10**, so assuming 1 would overstate significance. Our SCAR test (the mean with an empirical Newey–West SE) follows the BMP logic.

**Results.** Mean CAR = **−0.085%** (95% CI [−0.40, +0.23], p = 0.60). Mean SCAR = −0.035 (p = 0.71).

---

## 9. Dispersion tests: D1 and D2

**Idea.** If the Fed causes big moves in *both* directions, +3% and −3% average to zero, and a mean test misses the effect completely. Dispersion tests ask instead: **do FOMC windows move more than normal days, in either direction?**

### D1 (primary dispersion test)

Under no effect, SCAR follows a t-distribution with ν degrees of freedom, so

$$E[SCAR^2] = \frac{\nu}{\nu-2} \approx \frac{199}{197} = 1.010$$

For each event we compute $z_i = SCAR_i^2 - \frac{\nu_i}{\nu_i - 2}$ and test whether mean(z) > 0, one-sided, with Newey–West, using the same function as every other test.

- **One-sided** because the hypothesis ("FOMC days move markets more") has a direction, and that direction was stated before looking.
- **Not demeaned:** using SCAR² around zero means D1 detects *any* departure, whether a shift in the mean, extra spread, or both.
- **Why not the textbook chi-square variance test?** It assumes normal returns, and it is notoriously unreliable with fat tails, which stock returns have. The Newey–West version needs no normality for its SE.

**Result.** Mean SCAR² = **1.20** vs 1.01 expected (variance ratio 1.19, 95% CI 0.69 to 1.70), p = **0.23**.

**The leave-one-out lesson.** Dropping just **2022-03-16** (SCAR +3.9, so SCAR² = 15.3) takes D1's t-statistic from 0.76 to 0.15. Squares let one extreme event dominate.

### D2 (secondary): the same with absolute values

$$E|SCAR| = E|t_\nu| = \frac{2\sqrt{\nu}\,\Gamma\!\left(\frac{\nu+1}{2}\right)}{\sqrt{\pi}\,(\nu-1)\,\Gamma\!\left(\frac{\nu}{2}\right)} \approx 0.801$$

D2 is less driven by extremes (a SCAR of 3.9 contributes 3.9, not 15.3). Result: 0.826 vs 0.801, p = 0.39. In percent: the mean |CAR| is **1.48%** against **1.45%** expected (ratio 1.02).

### Calibration, by simulation

With normal returns, D1 rejects 3.55% of the time and D2 4.4% (nominal 5%). With fat-tailed t(4) returns, they reject only 1.95% and 1.35%: they become **conservative**. Power is the real issue. If FOMC days were truly 10% more volatile (SD × 1.10), D1 would detect it only **26%** of the time.

**Interview line.** *"A mean test can miss reactions that go in both directions, so I also tested whether squared standardized reactions exceed their expected value under no effect. The result wasn't significant, and it was driven mostly by a single event."*

---

## 10. Volatility regimes and look-ahead bias

### Why VIX at day −2

In our data (2015–2025), a day's market return and that **same day's** VIX change have a correlation of **−0.79**. On the 102 days the market fell more than 2%, VIX rose by 5.0 points on average.

- **VIX at day 0** contains the reaction itself. A bad FOMC day pushes VIX up, so the event lands in "high VIX" *because* the market fell. That gives a circular result.
- **VIX at day −1** is subtler. The event window starts at day −1, so the day −1 return is part of the CAR, and VIX at the close of day −1 moves with that same return.
- **VIX at day −2** is fully known before the first return in the window.

**Rule:** a variable used to split or condition the sample must be fixed *before* the outcome you measure begins. Measuring it at the same time isn't enough. This is **look-ahead bias**.

### The threshold

The main rule is a **median split** of day −2 VIX across the 87 events: 16.39, giving 43 high and 44 low. It maximizes power, because the groups are equal in size.

*Is the full-sample median a form of look-ahead?* In 2015 nobody knew the 2015–2025 median. But the threshold uses **only VIX levels, never returns**, so it can't steer CARs into one group. It describes "the calmer half vs the more stressed half of these meetings". A fully real-time rule (VIX above its own trailing one-year median) gives the same conclusion.

Robustness rules: VIX > 20, the trailing median, top vs bottom third, a 5-day average VIX, and a **continuous** regression of CAR on VIX. A continuous variable cut into two groups throws information away (VIX 21 and VIX 60 both become "high").

### A dummy regression is a difference in means

$$CAR_i = a + b\cdot High_i + e_i$$

- For low-VIX events the prediction is a, so **a** = the low-group mean.
- For high-VIX events it is a + b, so **b** = mean(high) − mean(low).

We use a regression rather than two separate group tests because:
1. Newey–West SEs handle the unequal noise between groups, as Welch's t-test does;
2. running it on the **full time-ordered sample** accounts for regimes clustering in time (2020–22: 22 high vs 1 low).

### Result

Δ mean CAR = **+0.23** points (95% CI [−0.51, +0.97], p = 0.54). Across threshold rules, the estimate ranges from **−0.33 to +0.29**; the sign changes. When the sign changes with arbitrary choices, the honest summary is "no pattern".

---

## 11. The placebo difference-in-differences

### The puzzle

In high-VIX regimes, FOMC windows had larger squared reactions (Δ D1 = +0.79, p = 0.068, and **p = 0.004** under the trailing rule). Two stories fit equally well:

1. **"The Fed matters more in stressed markets."**
2. **"Stressed markets are jumpy on *every* day."** σ̂ comes from a window that ends six weeks earlier. When VIX is high, volatility has usually risen since then (volatility **clusters**), so SCAR² is inflated with or without the Fed.

Story 2 predicts that ordinary days at the same VIX level show the same pattern. Story 1 predicts they don't. **A placebo test distinguishes the two.**

### The design

1. **Eligible days:** 1,768 trading days at least 6 trading days away from any FOMC decision.
2. **Identical pipeline:** each eligible day gets the same estimation window, model, CAR, SCAR and D1 *through the same functions*. As a check, feeding the real FOMC dates into this pipeline reproduces the main results with a difference of exactly 0.
3. **Matching:** for each FOMC event, the 10 eligible days closest in VIX at day −2, within ±6 months. Matching on time keeps the era and the staleness of σ̂ comparable. The average VIX gap is **0.30** points.
4. **Placebo studies:** draw one look-alike day per event, giving 87 placebo days; compute every statistic; repeat 2,000 times.
5. **Difference-in-differences:**

$$DiD = (\text{FOMC}_{high} - \text{FOMC}_{low}) - \overline{(\text{placebo}_{high} - \text{placebo}_{low})}$$

   The second term is how high-VIX days differ from low-VIX days *in general*. Subtracting it leaves what is specific to the Fed.
6. **Placebo p-value:** the share of placebo studies at least as far from the placebo average as the FOMC value. No t-distribution and no normality are assumed; the null distribution is taken from real market data.

The **decision rule was fixed in advance:** count it as an FOMC effect only if placebo p < 0.05 under the median rule.

### Result

| | FOMC | Placebo mean | DiD | Placebo p |
|---|---|---|---|---|
| Δ D1, median rule | 0.79 | 0.54 | +0.25 | **0.72** |
| Δ D1, trailing rule | 1.25 | **1.52** | −0.27 | 0.77 |

On all ordinary days, E[SCAR²] = **1.86** when VIX is high and **0.69** when it is low. That is the same pattern as on FOMC days, and even stronger. **Verdict: volatility clustering, not the Fed.**

### The bonus: measuring our own tests' error rates

Applying the analytic tests to the 2,000 placebo studies shows how often each one "finds" an effect where none exists:

| Analytic test | Rejects on placebo studies (nominal 5%) |
|---|---|
| Mean CAR | 3.0% |
| D1 pooled | 1.0% |
| Δ mean CAR (primary regime test) | 5.5% |
| Δ mean SCAR | 3.4% |
| **Δ D1** | **30.6%** |

So the primary tests are trustworthy, and the Δ D1 t-test is not. Its standard error assumes the high and low groups have comparable "normal" behaviour, and volatility clustering breaks that assumption.

**Interview line.** *"I didn't trust a p-value that could be explained by a known market property, so I built an empirical null from look-alike ordinary days. It showed the pattern wasn't Fed-specific, and it also showed that the analytic test had a 31% false-positive rate on real data."*

---

## 12. Multiple testing: Holm and Benjamini–Hochberg

**The problem.** At the 5% level, each true-null test has a 5% false-alarm chance. With 48 tests, about 2.4 false alarms are expected even if nothing is real.

### Holm: controls the family-wise error rate (FWER), the chance of even one false positive

Sort the p-values from smallest to largest. Compare the smallest with α/m, the next with α/(m−1), and so on, stopping at the first failure. Equivalently, the adjusted $p_{(i)} = \max_{j\le i} \min\{1, (m-j+1)\,p_{(j)}\}$.

**On our 3 confirmatory tests** (p = 0.225, 0.536, 0.595):
- 3 × 0.225 = **0.675**;
- 2 × 0.536 = 1.07, capped at **1.00**;
- 1 × 0.595 → 1.00 (the adjusted values can't decrease).

None survives. None was significant before correction either.

### Benjamini–Hochberg: controls the false discovery rate (FDR), the expected share of false positives among results called significant

Adjusted $p_{(i)} = \min_{j\ge i} \min\{1, \tfrac{m}{j}\,p_{(j)}\}$. Equivalently, reject the k smallest, where k is the largest i with $p_{(i)} \le \tfrac{i}{m}\alpha$.

**On the 48 industry tests:** the two smallest are banks at 0.0081 and tech at 0.0093.
- 48 × 0.0081 / 1 = 0.39;
- 48 × 0.0093 / 2 = **0.223**;
- the running minimum makes both adjusted values **0.22**.

**0 of 48 survive.**

### Which one, when?

- **Holm** is strict and suits **confirmatory** claims. It is valid however the tests are correlated.
- **BH** is more lenient and suits **exploratory** screening. It is valid for independent or positively correlated tests.
- The families were defined in advance: 3 confirmatory market tests (Holm) and 48 exploratory industry tests (BH).

**Robustness variants are not corrected.** They re-test the *same* hypothesis under different choices, so they are judged on **consistency**, not on a count of significant results.

---

## 13. Researcher degrees of freedom and pre-specification

**The garden of forking paths.** Windows, models, thresholds, lags and samples each offer several reasonable choices. Try enough combinations and something will be "significant". The defences used in this project:

1. **Primary tests were fixed before their results were seen:** mean CAR and D1 (Phase 4), Δ mean CAR (Phase 5), and the placebo rule for D1 (Phase 6).
2. **Robustness checks are reported together**, not selected.
3. **The design was fixed before any return was looked at** (Phase 2).

**How the [0, 0] result was handled.** On the decision day alone, high-VIX markets reacted +0.47 points more positively (p = 0.048). It is reported, not hidden, but it is not called a finding, because:
- it wasn't pre-specified;
- it is one of seven variants;
- the Δ CAR test's true error rate is 5.5%, so one p near 0.05 among seven is roughly what chance produces;
- it vanishes once day +1 is included (Δ = +0.03).

The right next step is an **out-of-sample** test on new FOMC meetings, with the hypothesis written down beforehand.

---

## 14. How we know the code is right

| Check | Result |
|---|---|
| Known-answer test: simulate α = 0.01, β = 1.3 | Recovered exactly without noise; 0.0094 and 1.2998 with noise |
| Hand-coded OLS vs `statsmodels`, all 1,068 regressions | Largest difference 3.6 × 10⁻¹⁵ |
| Hand-coded Newey–West (mean and regression) vs `statsmodels` | Largest difference 1.6 × 10⁻¹⁵ |
| Hand-coded Holm and BH vs `statsmodels` | Largest difference 1.1 × 10⁻¹⁶ |
| Variance formulas: simulated events with no effect | SD of SCAR = 1.004 and 1.001 (target 1) |
| Size: tests on simulated studies with no effect | 3.55%–6.35% (nominal 5%) |
| Power: a +0.6% effect, and a volatility × 1.5 effect | 83% and 99.7% |
| Size on *real* data (the placebo studies) | See §11 |
| Full rerun | Every committed result reproduces byte for byte |

The principle: **every estimator is checked against an independent implementation, and every test is checked by simulation for how often it gives false positives (size) and how often it detects real effects (power)**.

---

## 15. Limitations and causality

- **Power.** The minimum detectable effects are about 0.6% (mean) and about 1.2% (regime difference). Smaller effects could exist undetected.
- **Daily data.** Same-day news contaminates the measurement. Intraday windows of about 30 minutes around 2:00 pm would isolate the announcement (Gürkaynak, Sack & Swanson, 2005).
- **No surprise measure.** Without fed funds futures (Kuttner, 2001) we can't separate hawkish from dovish surprises. Opposite reactions cancel in the mean, and the dispersion tests capture them only partly.
- **Association, not causation.** VIX regimes coincide with eras and policy cycles. Even a significant regime difference wouldn't show that *the VIX level* causes larger reactions. To get closer to causation one would want to:
  1. measure the surprise, so that the *same* surprise can be compared across regimes;
  2. use intraday windows to rule out same-day confounders;
  3. control for the policy cycle (hikes vs cuts vs holds) and for the size of the surprise in a regression.
- **The model of normal returns.** The constant-mean model with a stale σ̂ understates normal volatility when it has recently risen. The placebo design absorbs this, but the analytic D1 benchmark does not.
- **Data vintages.** Revisions to the French library can shift results slightly. Use the committed vintage for exact reproduction.

---

## 16. Interview practice: questions and model answers

**Q1. Summarize your project in a minute.** → See §0.

**Q2. Why can't you use the market model for the market?**
Regressing the market on itself gives β = 1 and α = 0, so every abnormal return would be exactly zero. For the aggregate market I used the constant-mean model. For industries, where the market model makes sense, I used it with excess returns on both sides.

**Q3. Why is an abnormal return not just the raw return?**
The raw return includes what would have happened anyway: the normal drift and, for industries, the market's move. In my data the raw average 3-day excess return was +0.05%, but the average CAR was −0.085%. The sign flipped because markets drift upward on any three days.

**Q4. Why these windows?**
The estimation window is about a year, ending 30 days before the event: long enough for precision, recent enough to be relevant, with a gap so anticipation doesn't contaminate "normal". I also removed other FOMC days from it. The event window [−1, +1] captures pre-announcement drift, the 2 pm statement and the press-conference spillover. Wider windows add noise in proportion to the square root of the length.

**Q5. Why exclude the emergency cuts?**
Their timing was a response to market turmoil, so their returns mix the Fed with the crisis. Including them would also put two extreme events into the high-VIX group, a form of selection bias. They're in a sensitivity check, and the conclusions don't change.

**Q6. What is Newey–West, and why use it here?**
It's a standard error that stays valid when observations have unequal variance and are correlated with their neighbours. My events have very different noise levels, and they're ordered in time, so neighbouring meetings can share conditions. It adds the covariances between nearby observations with weights that decline with distance. I show lags 0 to 6, and the conclusion doesn't change.

**Q7. Your Newey–West SE was smaller than the simple SE. Isn't that strange?**
It means the CARs of consecutive meetings are slightly negatively correlated, so a big move tends to be partly reversed at the next meeting. Positive correlation would make the SE larger. It's estimated from limited data, which is why I report several lags and cross-checked with the placebo distribution.

**Q8. What does your p-value of 0.60 mean?**
If the Fed truly had no average effect, noise alone would produce an average at least this far from zero about 60% of the time. It is *not* the probability that there's no effect.

**Q9. Your result is null. What did you learn?**
Three things:
1. The CI rules out large effects: regime differences above about 1 point, and average reactions outside −0.40% to +0.23%.
2. A pattern that looked significant was an artefact of volatility clustering.
3. A commonly used test has a 31% false-positive rate in this setting.

A well-designed null with a confidence interval is informative.

**Q10. How did you deal with reactions in opposite directions cancelling out?**
I added dispersion tests: is the average squared standardized reaction larger than expected under no effect? It wasn't significant, and leave-one-out showed it was driven mostly by a single event.

**Q11. Why VIX at day −2, not day −1 or day 0?**
VIX and market returns are almost mirror images on the same day (correlation −0.79 in my data). VIX at day 0 contains the reaction, and VIX at day −1 moves with the day −1 return, which is part of my CAR. Using either would create a regime difference mechanically. Day −2 is the last point fully known before the window starts.

**Q12. Isn't a full-sample median split itself look-ahead bias?**
In a weak sense, yes: nobody knew the 2015–2025 median in 2015. But the threshold uses only VIX levels, never returns, so it can't push CARs into one group. A real-time rule, VIX above its own trailing one-year median, gives the same conclusion.

**Q13. Why a regression with a dummy rather than a two-sample t-test?**
The coefficient on the dummy *is* the difference in means. Running it as a regression on the time-ordered sample lets Newey–West handle both the unequal noise of the two groups and the fact that regimes cluster in time.

**Q14. Explain your placebo test.**
For every FOMC day I picked look-alike ordinary days with the same VIX level, within six months, and ran them through the identical pipeline 2,000 times. That gives the distribution of each statistic when there's no Fed, including fat tails and volatility clustering. The FOMC value sat in the middle of that distribution (p = 0.72). Subtracting the placebo high-minus-low difference is a difference-in-differences.

**Q15. How do you know your p-values are right?**
Three ways:
1. Simulations on artificial data with no effect, where the tests reject about 5% of the time.
2. Applying the same tests to 2,000 placebo studies on real data. The primary tests reject 1–5.5% of the time; one secondary test rejects 31% of the time, and I don't trust that one.
3. Cross-checking every estimator against `statsmodels`.

**Q16. What's the difference between Holm and Benjamini–Hochberg?**
Holm controls the probability of *any* false positive in the family, so it is strict and suits confirmatory claims. BH controls the expected *share* of false positives among the discoveries, so it is more lenient and suits exploratory screens. I used Holm for my 3 confirmatory tests and BH for 48 exploratory industry tests. Nothing survived.

**Q17. You found p = 0.048 for the [0, 0] window. Why isn't that a finding?**
It wasn't pre-specified, it's one of seven robustness variants, and the test's true false-positive rate is about 5.5%, so one hit near 0.05 is what chance produces. It also disappears once day +1 is included. I'd test it out of sample on new meetings, with the hypothesis written down first.

**Q18. Is this causal?**
No. Regimes coincide with eras and policy cycles, daily data mix in other news, and I don't measure the policy surprise. A causal version would compare the reaction to the *same* surprise across regimes, using intraday windows.

**Q19. What would you do with three more months?**
1. Get intraday index or futures data and measure surprises from fed funds futures.
2. Estimate a regression of the intraday reaction on the surprise, the VIX regime and their interaction.
3. Add other central banks to raise power.
4. Pre-register the day-0 hypothesis and test it on 2026 meetings.

**Q20. Explain a confidence interval to a non-statistician.**
It's the range of effect sizes that are consistent with the data. Ours for the regime difference runs from about −0.5 to +1.0 percentage points. Zero is inside, so we can't say there is a difference, and anything bigger than about 1 point is outside, so we can say there isn't a large one.

**Q21. What was the hardest decision in the project?**
Not treating the p = 0.004 result as a finding. It was the kind of number that ends up in a paper's abstract. The placebo test showed it was a property of volatile markets in general. Building the check that could falsify my own most exciting result was the most important step.

---

## 17. Glossary

| Term | Meaning |
|---|---|
| **AR (abnormal return)** | Actual return minus the model's normal return |
| **CAR** | Sum of ARs over the event window |
| **SCAR** | CAR divided by its estimated standard deviation under no effect |
| **Constant-mean model** | Normal return = average return in the estimation window |
| **Market model** | Normal return = α + β × market return, fitted by OLS |
| **Estimation window** | Quiet period used to learn "normal" ([−250, −30]) |
| **Event window** | Days around the event where ARs are measured ([−1, +1]) |
| **Excess return** | Return minus the risk-free rate |
| **Standard error (SE)** | How much an estimate would vary across repeated samples |
| **t-statistic** | Estimate divided by its SE |
| **p-value** | Probability of data at least this extreme if there is no effect |
| **Confidence interval** | Range of effect sizes consistent with the data (95%) |
| **Power** | Probability of detecting a real effect of a given size |
| **MDE / MDD** | Smallest effect (or difference) detectable with 80% power |
| **Size** | Actual false-positive rate of a test (should equal the nominal 5%) |
| **Heteroskedasticity** | Unequal noise across observations |
| **Autocorrelation** | Correlation between observations close in time |
| **Newey–West (HAC)** | SE robust to heteroskedasticity and autocorrelation |
| **Bartlett weights** | Declining weights 1 − k/(L+1) for distant neighbours |
| **BMP test** | Test of mean SCAR using its actual cross-event spread |
| **D1 / D2** | Dispersion tests on SCAR² and \|SCAR\| against their no-effect expectations |
| **Look-ahead bias** | Using information not available at the time a decision is made |
| **Volatility clustering** | Volatile days tend to be followed by volatile days |
| **Placebo test** | Running the same analysis where no effect can exist |
| **Difference-in-differences** | (Treated A − Treated B) − (Control A − Control B) |
| **FWER / Holm** | Chance of any false positive / procedure that controls it |
| **FDR / Benjamini–Hochberg** | Expected share of false discoveries / procedure that controls it |
| **Pre-specification** | Fixing hypotheses and tests before seeing the results |
| **Selection bias** | Sample membership related to the outcome |
