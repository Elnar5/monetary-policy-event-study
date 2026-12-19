"""Phase 2: event-study design (windows on the trading-day calendar).

All windows are measured in TRADING days relative to day 0 (the FOMC decision date),
using the trading calendar of the Kenneth French daily data.

    ...--[ estimation window: -250 .. -30 ]-- gap (-29..-2, unused) --[ event window: -1 .. +1 ]--...

Design choices (explained in docs/methodology.md and CLAUDE.md):
* Estimation window [-250, -30]: ~1 year of history to learn "normal" returns (mu, sigma, and
  for Option B alpha and beta). It ends 30 days before the event so that pre-announcement
  anticipation cannot leak into the "normal" benchmark, and so that the benchmark and the
  event-window returns come from separate days (independence, needed in Phase 4).
* Clean estimation windows: the [-1, +1] days around every OTHER FOMC decision (scheduled,
  unscheduled, or pre-sample 2014) are removed from each estimation window, because FOMC
  days are not "normal" days. Including them would bias abnormal returns toward zero.
* Event window [-1, +1]: day -1 (pre-FOMC drift / leakage), day 0 (2:00 pm statement during
  trading hours), day +1 (press-conference reaction that spills into the next session).

This module only builds the windows. Abnormal returns are computed in Phase 3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --- Design constants ----------------------------------------------------------
EST_WINDOW = (-250, -30)        # estimation window, inclusive, in trading days
EVENT_WINDOW = (-1, 1)          # main event window, inclusive
EXCLUDE_AROUND_FOMC = (-1, 1)   # days around OTHER FOMC decisions removed from estimation windows
ALT_EVENT_WINDOWS = {           # robustness windows for Phase 6
    "[0,0]": (0, 0),
    "[0,+1]": (0, 1),
    "[-1,-1]": (-1, -1),
}
MIN_EST_DAYS = 150              # sanity floor on clean estimation days (fails loudly if violated)
COVID_CRASH_DAY = pd.Timestamp("2020-03-16")  # largest one-day drop in the sample (Mkt-RF = -12%)


def day0_position(calendar: pd.DatetimeIndex, date: pd.Timestamp) -> int:
    """Index of day 0 on the trading calendar.

    If the decision date is not a trading day (2020-03-15 was a Sunday), day 0 is the
    NEXT trading day: the first session in which the market can react.
    """
    pos = int(calendar.searchsorted(date))  # first trading day >= date
    if pos >= len(calendar):
        raise ValueError(f"{date.date()} is after the end of the trading calendar")
    return pos


def window_positions(day0_pos: int, window: tuple[int, int]) -> np.ndarray:
    """Calendar positions covered by a window (start, end) relative to day 0, inclusive."""
    return np.arange(day0_pos + window[0], day0_pos + window[1] + 1)


def fomc_exclusion_positions(calendar: pd.DatetimeIndex, fomc: pd.DataFrame,
                             around: tuple[int, int] = EXCLUDE_AROUND_FOMC) -> dict[int, np.ndarray]:
    """For every FOMC decision in the list (all types), the positions of its [-1,+1] window.

    Returned as {day0_pos: positions} so an event can skip its OWN window.
    """
    out = {}
    for d in fomc["decision_date"]:
        p = day0_position(calendar, d)
        out[p] = window_positions(p, around)
    return out


def estimation_positions(day0_pos: int, exclusions: dict[int, np.ndarray],
                         est_window: tuple[int, int] = EST_WINDOW) -> tuple[np.ndarray, int]:
    """Clean estimation-window positions for one event.

    Returns (positions kept, number of days removed because they sit next to another FOMC decision).
    """
    est = window_positions(day0_pos, est_window)
    other = [w for p, w in exclusions.items() if p != day0_pos]
    banned = np.unique(np.concatenate(other)) if other else np.array([], dtype=int)
    keep = est[~np.isin(est, banned)]
    return keep, len(est) - len(keep)


def build_event_design(calendar: pd.DatetimeIndex, fomc: pd.DataFrame,
                       est_window: tuple[int, int] = EST_WINDOW,
                       event_window: tuple[int, int] = EVENT_WINDOW) -> pd.DataFrame:
    """One row per event (scheduled + unscheduled; pre-sample dates are never events).

    Columns describe day 0, the event window, the clean estimation window, and flags.
    Runs consistency checks and raises if the design is invalid.
    """
    if not est_window[1] < event_window[0]:
        raise ValueError("Estimation window must end before the event window starts (gap needed)")

    exclusions = fomc_exclusion_positions(calendar, fomc)
    events = fomc[fomc["type"] != "pre_sample"]

    # Coverage check: the FOMC list must start no later than the earliest estimation window.
    # (Meetings are >= 26 trading days apart, so an unlisted earlier meeting's [-1,+1] window
    # could not reach into any estimation window.)
    first_listed = min(exclusions)

    rows = []
    for _, ev in events.iterrows():
        p0 = day0_position(calendar, ev["decision_date"])
        evw = window_positions(p0, event_window)
        est, n_excluded = estimation_positions(p0, exclusions, est_window)
        full_est = window_positions(p0, est_window)

        if full_est[0] < 0 or evw[-1] >= len(calendar):
            raise ValueError(f"Windows for {ev['decision_date'].date()} fall outside the data")
        if first_listed > full_est[0]:
            raise ValueError("FOMC list does not cover the earliest estimation window: add earlier dates")
        if len(est) < MIN_EST_DAYS:
            raise ValueError(f"{ev['decision_date'].date()}: only {len(est)} clean estimation days")

        rows.append({
            "decision_date": ev["decision_date"].date(),
            "type": ev["type"],
            "in_baseline": int(ev["in_baseline"]),
            "day0_date": calendar[p0].date(),
            "day0_pos": p0,
            "event_start": calendar[evw[0]].date(),
            "event_end": calendar[evw[-1]].date(),
            "est_start": calendar[full_est[0]].date(),
            "est_end": calendar[full_est[-1]].date(),
            "est_days_total": len(full_est),
            "est_days_excluded_fomc": n_excluded,
            "est_days_clean": len(est),
            "est_contains_covid_crash": bool(calendar[full_est[0]] <= COVID_CRASH_DAY <= calendar[full_est[-1]]),
        })

    design = pd.DataFrame(rows)

    # Event windows of baseline events must not overlap each other.
    base = design[design["in_baseline"] == 1].sort_values("day0_pos")
    width = event_window[1] - event_window[0]
    if (np.diff(base["day0_pos"].to_numpy()) <= width).any():
        raise ValueError("Overlapping event windows among baseline events")

    return design
