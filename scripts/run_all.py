"""Reproduce the whole project with one command.

    .venv\\Scripts\\python.exe scripts\\run_all.py              # use data already in data/
    .venv\\Scripts\\python.exe scripts\\run_all.py --download   # (re-)download raw data first

Steps, in order (each stops the run if it fails, including its built-in checks):
    01  download main data (only if missing, or with --download)
    01b download extended-sample data (only if missing, or with --download)
    02  event-study design            -> results/event_design.csv
    03  abnormal returns              -> results/ar_*.csv, car_*.csv, market_model_params.csv
    04  inference (mean + dispersion) -> results/inference_*.csv
    05  volatility regimes            -> results/regime_*.csv
    06  robustness + placebo          -> results/placebo_*.csv, robustness_*.csv, multiple_testing.csv
    07  figures and tables            -> results/figures/, results/tables/

Note: --download fetches the CURRENT vintage of the Kenneth French data, which the library
revises from time to time; results can then differ slightly from the committed ones.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MAIN_FILES = ["F-F_Research_Data_Factors_daily.csv", "12_Industry_Portfolios_Daily.csv", "VIXCLS.csv"]
EXT_FILES = ["F-F_Research_Data_Factors_daily_ext.csv", "VIXCLS_ext.csv"]
STEPS = ["02_design.py", "03_abnormal_returns.py", "04_inference.py", "05_regimes.py",
         "06_robustness.py", "07_figures.py"]


def run(script: str) -> None:
    t0 = time.time()
    print(f"\n>>> {script}", flush=True)
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT)
    if res.returncode != 0:
        sys.exit(f"STOPPED: {script} failed (exit code {res.returncode}).")
    print(f"<<< {script} done in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    force = "--download" in sys.argv
    if force or not all((DATA / f).exists() for f in MAIN_FILES):
        run("01_download_data.py")
    else:
        print("Main data present: skipping 01 (use --download to refresh).")
    if force or not all((DATA / f).exists() for f in EXT_FILES):
        run("01b_download_extended.py")
    else:
        print("Extended data present: skipping 01b (use --download to refresh).")
    for s in STEPS:
        run(s)
    print("\nAll steps completed. Outputs are in results/.")


if __name__ == "__main__":
    main()
