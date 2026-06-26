#!/usr/bin/env python3
"""Generate Pallesen-style stacked decomposition chart for Sweden (ages 0-64)."""

from __future__ import annotations

import argparse
from pathlib import Path

from demographic_decomposition import DEFAULT_END_YEAR, run_decomposition


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "output")
    parser.add_argument("--scenario", default="steady")
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decomp, png_path = run_decomposition(
        args.data_dir,
        scenario_name=args.scenario,
        output_dir=args.output_dir,
        end_year=args.end_year,
    )
    baseline = decomp.attrs.get("baseline_year", 2002)
    last = int(decomp["year"].max())
    cum = decomp[decomp["year"] == last].iloc[0]
    print(f"Baseline {baseline} 0-64 population: {decomp.attrs.get('baseline_pop_0_64', 0):,.0f}")
    print(f"Through {last}:")
    print(f"  Foreign descent — net migration: {cum['net_migration_foreign_cumulative_pct']:+.1f}%")
    print(f"  Foreign descent — natural change: {cum['natural_change_foreign_cumulative_pct']:+.1f}%")
    print(f"  Swedish descent — net migration: {cum['net_migration_swedish_cumulative_pct']:+.1f}%")
    print(f"  Swedish descent — natural change: {cum['natural_change_swedish_cumulative_pct']:+.1f}%")
    print(f"Saved -> {png_path}")


if __name__ == "__main__":
    main()