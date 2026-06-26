#!/usr/bin/env python3
"""Compute summary statistics for Sweden population replacement (SCB data)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from plot_population_replacement import (
    ACTUAL_CUTOFF_YEAR,
    DEFAULT_SNAPSHOT_YEARS,
    aggregate_descent_share,
    aggregate_sex,
    foreign_share,
    generate_all_plots,
    load_birth_data,
    load_foreign_descent_data,
)
from population_data import DEFAULT_END_YEAR, PROJECTION_START_YEAR

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "output"


def summary_by_age_band(share_df: pd.DataFrame, year: int) -> pd.DataFrame:
    snap = share_df[share_df["year"] == year].copy()
    bins = [0, 15, 30, 45, 60, 75, 101]
    labels = ["0-14", "15-29", "30-44", "45-59", "60-74", "75+"]
    snap["age_band"] = pd.cut(snap["age"], bins=bins, labels=labels, right=False)

    grouped = snap.groupby("age_band", observed=True).agg(
        total=("total", "sum"),
        foreign=("foreign_share", lambda s: (s * snap.loc[s.index, "total"]).sum()),
    )
    grouped["foreign_share_pct"] = 100 * grouped["foreign"] / grouped["total"]
    grouped["year"] = year
    return grouped.reset_index()


def _year_stats(df: pd.DataFrame, year: int, foreign_group: str) -> tuple[float, float, float]:
    snap = df[df["year"] == year]
    total = snap["count"].sum()
    foreign = snap[snap["group"] == foreign_group]["count"].sum()
    return total, foreign, 100 * foreign / total if total else 0.0


def write_summary(
    birth_share: pd.DataFrame,
    descent_share: pd.DataFrame,
    birth_df: pd.DataFrame,
    descent_df: pd.DataFrame,
    end_year: int,
) -> None:
    lines = ["# Sweden population replacement profile (SCB data)\n"]
    lines.append("Data source: [Statistics Sweden PxWebApi v2](https://api.scb.se/OV0104/v2beta/api/v2/)\n")
    lines.append(
        f"- **Foreign-born actuals**: TAB4823 (2000–{ACTUAL_CUTOFF_YEAR}); "
        f"**Foreign-born projections**: TAB6578 ({PROJECTION_START_YEAR}–{end_year})\n"
    )
    lines.append(
        f"- **Foreign descent actuals**: TAB4824 detailed rollup (2002–{ACTUAL_CUTOFF_YEAR}); "
        f"**Foreign descent projections**: custom cohort model ({PROJECTION_START_YEAR}–{end_year})\n"
    )

    lines.append("## Foreign-born (born abroad only)\n")
    for year in [2000, 2010, 2020, ACTUAL_CUTOFF_YEAR, 2030, 2040, 2050, 2060, end_year]:
        if year not in birth_share["year"].unique():
            continue
        total, foreign, pct = _year_stats(birth_df, year, "foreign_born")
        tag = " (projected)" if year > ACTUAL_CUTOFF_YEAR else ""
        lines.append(f"- **{year}{tag}**: {total/1e6:.2f}M total; {pct:.1f}% foreign-born ({foreign/1e6:.2f}M)")

    lines.append("\n## Foreign descent (incl. 2nd generation born in Sweden)\n")
    for year in [2002, 2010, 2020, ACTUAL_CUTOFF_YEAR, 2030, 2040, 2050, 2060, end_year]:
        if year not in descent_share["year"].unique():
            continue
        total, foreign, pct = _year_stats(descent_df, year, "foreign_descent")
        tag = " (projected)" if year > ACTUAL_CUTOFF_YEAR else ""
        lines.append(f"- **{year}{tag}**: {pct:.1f}% foreign descent ({foreign/1e6:.2f}M)")

    lines.append("\n## Foreign-born share by age band\n")
    lines.append("| Year | 0-14 | 15-29 | 30-44 | 45-59 | 60-74 | 75+ |")
    lines.append("|------|------|-------|-------|-------|-------|-----|")
    for year in [2000, 2010, 2020, ACTUAL_CUTOFF_YEAR, 2030, 2040, 2050, 2060, end_year]:
        if year not in birth_share["year"].unique():
            continue
        bands = summary_by_age_band(birth_share, year)
        row = " | ".join(f"{v:.1f}%" for v in bands["foreign_share_pct"])
        suffix = " (proj.)" if year > ACTUAL_CUTOFF_YEAR else ""
        lines.append(f"| {year}{suffix} | {row} |")

    lines.append("\n## Foreign descent share by age band\n")
    lines.append("| Year | 0-14 | 15-29 | 30-44 | 45-59 | 60-74 | 75+ |")
    lines.append("|------|------|-------|-------|-------|-------|-----|")
    for year in [2002, 2010, 2020, ACTUAL_CUTOFF_YEAR, 2030, 2040, 2050, 2060, end_year]:
        if year not in descent_share["year"].unique():
            continue
        bands = summary_by_age_band(descent_share, year)
        row = " | ".join(f"{v:.1f}%" for v in bands["foreign_share_pct"])
        suffix = " (proj.)" if year > ACTUAL_CUTOFF_YEAR else ""
        lines.append(f"| {year}{suffix} | {row} |")

    (OUTPUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    if not (DATA_DIR / "birth_region.csv").exists():
        raise SystemExit("Run fetch_scb_population.py first to download SCB data.")

    birth_df = load_birth_data(DATA_DIR, projection="scb")
    descent_df = load_foreign_descent_data(DATA_DIR, projection="steady", rollup=True)
    end_year = min(DEFAULT_END_YEAR, int(descent_df["year"].max()))

    birth_share = foreign_share(aggregate_sex(birth_df), "foreign_born")
    descent_share = foreign_share(aggregate_sex(descent_df), "foreign_descent")
    write_summary(birth_share, descent_share, birth_df, descent_df, end_year)

    print("Generating plots...")
    generate_all_plots(
        descent_df,
        birth_df,
        OUTPUT_DIR,
        years=DEFAULT_SNAPSHOT_YEARS,
        dpi=180,
        end_year=end_year,
        projection="steady",
        data_dir=DATA_DIR,
        metric="descent",
    )
    print(f"Analysis complete. Outputs in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()