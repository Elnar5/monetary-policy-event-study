"""Phase 2: build the event-study design table and check it.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\02_design.py

Output: results/event_design.csv (one row per event: day 0, windows, clean-day counts, flags).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data import FF_FACTORS, load_csv, load_fomc_dates  # noqa: E402
from src.design import EST_WINDOW, EVENT_WINDOW, build_event_design  # noqa: E402


def main():
    calendar = load_csv(FF_FACTORS).index
    fomc = load_fomc_dates()
    design = build_event_design(calendar, fomc)

    out = ROOT / "results" / "event_design.csv"
    design.to_csv(out, index=False)

    base = design[design.in_baseline == 1]
    gaps = np.diff(base.day0_pos.to_numpy())
    print(f"Estimation window {EST_WINDOW}, event window {EVENT_WINDOW}")
    print(f"Events: {len(base)} baseline + {len(design) - len(base)} sensitivity (unscheduled)")
    print(f"Trading days between consecutive baseline events: min {gaps.min()}, max {gaps.max()}")
    print("Clean estimation days per baseline event:",
          base.est_days_clean.describe()[["min", "50%", "max"]].to_dict())
    print("Days removed (other FOMC windows) per baseline event:",
          base.est_days_excluded_fomc.describe()[["min", "50%", "max"]].to_dict())
    print("Baseline events with COVID crash in estimation window:",
          int(base.est_contains_covid_crash.sum()))
    print("Events whose day 0 is not the decision date:")
    moved = design[design.day0_date != design.decision_date]
    print(moved[["decision_date", "day0_date", "type"]].to_string(index=False) if len(moved) else "  none")
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
