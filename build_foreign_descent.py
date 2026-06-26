#!/usr/bin/env python3
"""Build foreign descent combined datasets (actuals + projection) for a scenario."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="steady")
    parser.add_argument("--fetch", action="store_true", help="Run fetch_scb_population.py first")
    parser.add_argument("--end-year", type=int, default=2070)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).parent

    if args.fetch or not (DATA_DIR / "foreign_descent_actual.csv").exists():
        subprocess.check_call([sys.executable, str(root / "fetch_scb_population.py")])

    subprocess.check_call(
        [sys.executable, str(root / "project_custom.py"), "--scenario", args.scenario, "--end-year", str(args.end_year)]
    )
    print(f"\nReady:")
    print(f"  {DATA_DIR / f'foreign_descent_detail_rollup_combined_{args.scenario}.csv'}  (primary — incl. 2nd gen)")
    print(f"  {DATA_DIR / f'foreign_descent_combined_{args.scenario}.csv'}  (SCB rough division)")


if __name__ == "__main__":
    main()