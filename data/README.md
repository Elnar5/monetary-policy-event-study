# Data

Everything in this folder except this README and `fomc_dates.csv` is **downloaded by code**
and git-ignored. To rebuild it, run from the project root:

```
.venv\Scripts\python.exe scripts\01_download_data.py
```

Sample period downloaded: **2013-01-01 to 2025-12-31**. The first event is in January 2015,
so the extra two years give room for a 250-trading-day estimation window.

| File | Source | Series | Frequency / units | Rows (as downloaded) |
|---|---|---|---|---|
| `F-F_Research_Data_Factors_daily.csv` | Kenneth R. French Data Library | `Mkt-RF`, `SMB`, `HML`, `RF` | Trading days, **percent per day** | 3,270 (2013-01-02 to 2025-12-31) |
| `12_Industry_Portfolios_Daily.csv` | Kenneth R. French Data Library | 12 industries, **value-weighted** (table 0) | Trading days, **percent per day** | 3,270 (same dates) |
| `VIXCLS.csv` | FRED (St. Louis Fed) | `VIXCLS`, CBOE VIX close | Weekdays, **index points** | 3,392 (95 NaN = market holidays) |
| `fomc_dates.csv` | Federal Reserve Board (hand-curated) | FOMC decision dates | Event list | 122 (87 scheduled + 2 unscheduled + 8 pre-sample 2014 + 25 extended-sample 2010–2013) |
| `F-F_Research_Data_Factors_daily_ext.csv` | Kenneth R. French Data Library | as above | Trading days, percent | 3,900 (2010-07-01 to 2025-12-31), Phase 6 extension only |
| `VIXCLS_ext.csv` | FRED | `VIXCLS` | Weekdays, index points | 4,045 (118 NaN = holidays), Phase 6 extension only |

## Sources and manual fallbacks

If an automatic download fails, download the file below by hand and save it under the name in
the table above.

- **Fama–French factors (daily):**
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip
  Data library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- **12 industry portfolios (daily):**
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/12_Industry_Portfolios_Daily_CSV.zip
  The ZIP contains value-weighted *and* equal-weighted blocks; we use the **value-weighted** block.
- **VIX:** https://fred.stlouisfed.org/series/VIXCLS (CSV: `https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS`).
  `download_vix` tries three routes in order and prints which one it used:
  1. FRED via pandas-datareader;
  2. FRED's direct CSV link (pandas-datareader was refused in Phase 6: "Access Denied");
  3. **Cboe's own VIX history file**, https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv.
     FRED refused both of its routes on 2026-12-19 (HTTP 403 to automated clients).
     - Cboe calculates the VIX and is FRED's source for `VIXCLS`. On 2026-12-19 Cboe's `CLOSE` equalled
       `VIXCLS` on every day of 2010-07-01..2025-12-31, with a largest difference of exactly 0, and the
       two sources have the same holidays.
     - Cboe lists trading days only, so the code places its closes on FRED's weekday calendar, with
       holidays left empty. The saved `VIXCLS.csv` and `VIXCLS_ext.csv` were byte-identical to the
       FRED-downloaded files.

  Manual fallback, only if all three routes fail:
  1. Open the CSV link in a browser. Keep the rows from 2013-01-01 to 2025-12-31 and save them as
     `data/VIXCLS.csv`. For the extension, keep 2010-07-01 to 2025-12-31 and save as `data/VIXCLS_ext.csv`.
  2. FRED's CSV has the columns `observation_date,VIXCLS`. Rename the first column to `date`, and leave
     missing values (holidays) empty.
  3. Rerun `scripts/run_all.py` **without** `--download`. With the flag, it would try FRED again.
- **Extended sample (Phase 6):** `scripts/01b_download_extended.py` downloads the same factor and VIX
  series from 2010-07-01 into separate `*_ext.csv` files. The main files are never overwritten, because
  the French library revises history between vintages. Vintage check on 2026-12-19: the overlapping
  2013–2025 values were identical to the main files.

If you save a manual download, convert it to this layout: a `date` column (YYYY-MM-DD), then one
column per series, numbers in the source's original units.

## Variable notes

- **Units.** French returns are in percent: `0.52` means +0.52% that day. `Mkt-RF` is the market
  *excess* return (value-weighted US market minus the risk-free rate). Market return = `Mkt-RF + RF`.
  The industry returns are **raw** (not excess). For a market model, use industry excess return
  `industry − RF`, regressed on `Mkt-RF`, so both sides of the regression are measured the same way.
- **Units check (Phase 1).** Factor and industry files have identical trading-day calendars.
  The equal-weighted average of the 12 industries vs the market return gives correlation 0.974 and
  slope 0.93. A percent-vs-decimal mix-up would show a slope near 100 or 0.01. On 2020-03-16 the
  market is −11.99 and industries range from −14.64 to −8.67, as expected for that day.
- **RF precision.** RF is published with two decimals (0.00 to 0.02 %/day). The rounding error is
  at most 0.005 %/day, which is negligible next to daily equity volatility of about 1 %/day.
- **Missing-value codes.** The French library marks missing data as −99.99 or −999. None occur in
  this sample: every column's minimum is above −20.
- **VIX.** FRED lists every weekday. Its 95 NaN rows are all US market holidays, and every French
  trading day has a VIX value. The VIX measures the market's expected volatility over the next 30
  days, implied by S&P 500 option prices, in annualised percentage points.

## FOMC dates (`fomc_dates.csv`)

Columns: `decision_date` (second day of the meeting, the day the statement is released at
2:00 pm ET), `meeting_dates`, `type` (scheduled / unscheduled / pre_sample), `in_baseline` (1 = used in the main
analysis), `source_url`, `note`.

- **Event definition.** All **scheduled** FOMC meetings from 2015 to 2025, *including* meetings
  where rates were left unchanged (a hold is still a decision, and markets react to surprises).
  This gives **87 events**.
- **Excluded from the baseline (`in_baseline = 0`).** The two unscheduled emergency rate cuts,
  2020-03-03 and 2020-03-15. Their timing was a response to market stress, so their returns mix
  the Fed's decision with the crisis that prompted it. They are kept in the file for a sensitivity
  check. 2020-03-15 was a Sunday, so its first trading day is 2020-03-16.
- **Pre-sample 2014 meetings (`type = pre_sample`).** The 8 scheduled 2014 meetings, added in
  Phase 2. They are used **only** to remove FOMC days from the 2015 estimation windows and are
  never events. Source: `federalreserve.gov/monetarypolicy/fomchistorical2014.htm`. The page also
  lists an unscheduled 2014-03-04 call, which was not a rate decision (that day's release is about
  a term-deposit offering), so it is excluded.
- **Extended-sample rows (Phase 6 only; ignored by the main analysis via `load_fomc_dates()`):**
  - `type = pre_sample_ext`: 2010-12-14 and the 8 meetings of 2011. These only clean the 2012
    estimation windows.
  - `type = scheduled_ext`: the 16 meetings of 2012–2013, which are events in the 2012–2025 extension.
    In that extension the 2014 `pre_sample` meetings are also events.
  - Sources: `fomchistorical2010.htm` to `fomchistorical2013.htm`. Conference calls (2011-08-01,
    2011-11-28) and the unscheduled 2013-10-16 call were not rate decisions, so they are excluded.
  - Rates were at the zero lower bound in 2012–2014, so those decisions concerned guidance and asset
    purchases rather than the rate itself.
- **Not events.** FOMC actions that were not rate decisions: the unscheduled 2019-10-04 call, the
  notation votes of 2020-03-19, 03-23, 03-31 and 08-27, and 2025-08-22.
- **Sources.** Federal Reserve Board, "FOMC Historical Materials by Year"
  (`federalreserve.gov/monetarypolicy/fomchistoricalYYYY.htm`) for 2015–2020, and "Meeting
  calendars and information" (`federalreserve.gov/monetarypolicy/fomccalendars.htm`) for 2021–2025.
- **Verification (December 2026).**
  1. Compared line by line with the Fed pages above. The 2021 historical page returned 404, so
     2021 and late 2022 were read from the calendars page.
  2. Every one of the 122 dates has an official monetary-policy press release at
     `federalreserve.gov/newsevents/pressreleases/monetaryYYYYMMDDa.htm` (HTTP 200). Dates one
     day off returned 404, so the URL check does tell real dates from wrong ones.
