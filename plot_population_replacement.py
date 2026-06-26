#!/usr/bin/env python3
"""Plot Sweden population replacement charts from SCB CSV data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from foreign_descent import DESCENT_CHART_TITLE, DESCENT_METRIC_LABEL
from population_data import DEFAULT_END_YEAR, PROJECTION_START_YEAR

METRICS = {
    "descent": {
        "foreign_group": "foreign_descent",
        "swedish_group": "swedish_descent",
        "share_label": DESCENT_METRIC_LABEL,
        "title": DESCENT_CHART_TITLE,
        "file_prefix": "foreign_descent",
        "use_rollup": True,
    },
    "rough": {
        "foreign_group": "foreign_descent",
        "swedish_group": "swedish_descent",
        "share_label": "Foreign descent share — SCB rough division (%)",
        "title": "Foreign descent share by age (SCB rough division)",
        "file_prefix": "foreign_descent_rough",
        "use_detail": False,
    },
    "birth": {
        "foreign_group": "foreign_born",
        "swedish_group": "born_in_sweden",
        "share_label": "Foreign-born share (%)",
        "title": "Foreign-born share by age (born abroad only)",
        "file_prefix": "foreign_born",
    },
    "detail": {
        "foreign_group": "foreign_descent",
        "swedish_group": "swedish_descent",
        "share_label": "Foreign descent share (%)",
        "title": "Foreign descent share by age (detailed origin groups)",
        "file_prefix": "foreign_descent_detail",
        "use_detail": True,
    },
}

DEFAULT_SNAPSHOT_YEARS = [2000, 2010, 2020, 2024, 2030, 2040, 2050, 2060, 2070]
COHORT_AGES_2000 = [0, 10, 20, 30, 40, 50, 60, 70]
ACTUAL_CUTOFF_YEAR = 2024

plt.style.use("seaborn-v0_8-whitegrid")


def aggregate_sex(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["year", "age", "group"], as_index=False)["count"]
        .sum()
        .sort_values(["year", "age", "group"])
    )


def foreign_share(df: pd.DataFrame, foreign_label: str) -> pd.DataFrame:
    wide = df.pivot_table(index=["year", "age"], columns="group", values="count", aggfunc="sum").fillna(0)
    wide["total"] = wide.sum(axis=1)
    wide["foreign_share"] = wide[foreign_label] / wide["total"]
    return wide.reset_index()


def aggregate_descent_share(df: pd.DataFrame, foreign_group: str) -> pd.DataFrame:
    """Compute share with foreign descent, rolling up detail groups if needed."""
    if foreign_group == "foreign_descent" and "born_sweden_two_foreign_parents" in df["group"].values:
        keys = [c for c in df.columns if c not in ("count", "group")]
        df = df.copy()
        df["rollup"] = df["group"].map(
            lambda g: "foreign_descent"
            if g in ("foreign_born", "born_sweden_two_foreign_parents", "born_sweden_mixed_parents")
            else "swedish_descent"
        )
        df = df.groupby(keys + ["rollup"], as_index=False)["count"].sum().rename(columns={"rollup": "group"})
        foreign_group = "foreign_descent"
    return foreign_share(aggregate_sex(df), foreign_group)


def _mark_projection_zone(ax: plt.Axes, end_year: int) -> None:
    ax.axvline(ACTUAL_CUTOFF_YEAR, color="#666666", linestyle=":", linewidth=1.2, alpha=0.8)
    if end_year > ACTUAL_CUTOFF_YEAR:
        ax.axvspan(ACTUAL_CUTOFF_YEAR, end_year, color="#f0f0f0", alpha=0.35, zorder=0)


def plot_share_by_age(
    share_df: pd.DataFrame,
    *,
    title: str,
    filename: Path,
    years: list[int],
    dpi: int,
    end_year: int,
    y_label: str = "Share (%)",
) -> None:
    fig, (ax_main, ax_young) = plt.subplots(
        2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.08}
    )
    colors = plt.cm.viridis(np.linspace(0.1, 0.95, len(years)))
    ymax_main = min(100, share_df["foreign_share"].max() * 100 * 1.1)
    ymax_young = min(40, share_df[share_df["age"] <= 20]["foreign_share"].max() * 100 * 1.25)

    for ax, xmin, xmax, ymax, show_legend in [
        (ax_main, 15, 90, ymax_main, False),
        (ax_young, 0, 20, max(10, ymax_young), True),
    ]:
        for color, year in zip(colors, years):
            if year not in share_df["year"].unique():
                continue
            snap = share_df[(share_df["year"] == year) & (share_df["age"] >= xmin) & (share_df["age"] <= xmax)]
            projected = year > ACTUAL_CUTOFF_YEAR
            ax.plot(
                snap["age"],
                snap["foreign_share"] * 100,
                label=f"{year}{' (proj.)' if projected else ''}",
                color=color,
                linewidth=2.6 if year in (years[-1], ACTUAL_CUTOFF_YEAR) else 1.6,
                linestyle="--" if projected else "-",
            )
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(0, ymax)
        ax.grid(True, alpha=0.25)
        ax.set_ylabel(y_label)

    ax_young.set_xlabel("Age")
    ax_main.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax_main.tick_params(labelbottom=False)
    ax_young.legend(title="Year", ncol=3, fontsize=8, frameon=False, loc="upper left")
    fig.text(0.5, 0.01, "Lower panel: ages 0–20 (expanded scale)", ha="center", fontsize=9, color="#555")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.06)
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(
    share_df: pd.DataFrame,
    *,
    title: str,
    filename: Path,
    dpi: int,
    end_year: int,
) -> None:
    pivot = share_df.pivot(index="age", columns="year", values="foreign_share").reindex(range(0, 101))

    fig, ax = plt.subplots(figsize=(13, 8))
    im = ax.imshow(pivot.values * 100, aspect="auto", origin="lower", cmap="YlOrRd", vmin=0)

    year_cols = list(pivot.columns)
    tick_years = [y for y in year_cols if y % 10 == 0 or y in (ACTUAL_CUTOFF_YEAR, end_year)]
    ax.set_xticks([year_cols.index(y) for y in tick_years])
    ax.set_xticklabels(tick_years, rotation=45)
    ax.set_yticks(range(0, 101, 10))
    ax.set_yticklabels(range(0, 101, 10))
    if ACTUAL_CUTOFF_YEAR in year_cols:
        ax.axvline(year_cols.index(ACTUAL_CUTOFF_YEAR) + 0.5, color="white", linewidth=2, linestyle="--")
    ax.set_xlabel("Year")
    ax.set_ylabel("Age")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    fig.colorbar(im, ax=ax, label="Foreign origin share (%)")
    fig.tight_layout()
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_cohort_tracking(
    agg_df: pd.DataFrame,
    foreign_label: str,
    *,
    title: str,
    filename: Path,
    anchor_year: int,
    cohort_ages: list[int],
    dpi: int,
    end_year: int = DEFAULT_END_YEAR,
) -> None:
    totals = agg_df.pivot_table(index=["year", "age"], columns="group", values="count", aggfunc="sum").fillna(0)
    totals["total"] = totals.sum(axis=1)
    totals["foreign_share"] = totals[foreign_label] / totals["total"]
    totals = totals.reset_index()

    fig, ax = plt.subplots(figsize=(11, 7))
    _mark_projection_zone(ax, end_year)
    palette = plt.cm.plasma(np.linspace(0.1, 0.9, len(cohort_ages)))

    for color, age_anchor in zip(palette, cohort_ages):
        line = totals[(totals["year"] - totals["age"]) == (anchor_year - age_anchor)].sort_values("year")
        if line.empty:
            continue
        ax.plot(
            line["year"],
            line["foreign_share"] * 100,
            label=f"Age {age_anchor} in {anchor_year}",
            color=color,
            linewidth=2,
        )

    ax.set_xlabel("Year")
    ax.set_ylabel("Foreign origin share in cohort (%)")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.legend(title="Birth cohort", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_young_vs_old(
    share_df: pd.DataFrame,
    *,
    title: str,
    filename: Path,
    young_max_age: int,
    old_min_age: int,
    dpi: int,
    end_year: int,
) -> None:
    young = share_df[share_df["age"] < young_max_age].groupby("year").apply(
        lambda g: 100 * g["foreign_share"].mul(g["total"]).sum() / g["total"].sum(),
        include_groups=False,
    )
    old = share_df[share_df["age"] >= old_min_age].groupby("year").apply(
        lambda g: 100 * g["foreign_share"].mul(g["total"]).sum() / g["total"].sum(),
        include_groups=False,
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    _mark_projection_zone(ax, end_year)
    ax.plot(young.index, young.values, marker="o", linewidth=2.5, label=f"Ages 0-{young_max_age - 1}", color="#d62728")
    ax.plot(old.index, old.values, marker="o", linewidth=2.5, label=f"Ages {old_min_age}+", color="#1f77b4")
    ax.fill_between(young.index, young.values, old.values, alpha=0.12, color="#d62728")
    ax.set_xlabel("Year")
    ax.set_ylabel("Foreign origin share (%)")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_population_pyramid(
    agg_df: pd.DataFrame,
    foreign_label: str,
    *,
    year: int,
    title: str,
    filename: Path,
    dpi: int,
) -> None:
    snap = agg_df[agg_df["year"] == year].copy()
    native_label = [g for g in snap["group"].unique() if g != foreign_label][0]

    native = snap[snap["group"] == native_label].set_index("age")["count"]
    foreign = snap[snap["group"] == foreign_label].set_index("age")["count"]
    ages = sorted(snap["age"].unique())

    fig, ax = plt.subplots(figsize=(10, 10))
    y = np.array(ages)
    ax.barh(y, -native.reindex(ages, fill_value=0), height=0.9, color="#4c78a8", label="Swedish origin")
    ax.barh(y, foreign.reindex(ages, fill_value=0), height=0.9, color="#e45756", label="Foreign origin")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(range(0, 101, 5))
    ax.set_xlabel("Population")
    ax.set_ylabel("Age")
    ax.set_title(f"{title} ({year})", fontsize=14, fontweight="bold", pad=12)

    xmax = max(native.max(), foreign.max())
    ticks = np.linspace(-xmax, xmax, 9)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{abs(int(t)):,}" for t in ticks])
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_national_trend(
    agg_df: pd.DataFrame,
    foreign_label: str,
    *,
    title: str,
    filename: Path,
    dpi: int,
    end_year: int,
) -> None:
    yearly = agg_df.groupby(["year", "group"])["count"].sum().unstack(fill_value=0)
    yearly["total"] = yearly.sum(axis=1)
    yearly["foreign_pct"] = 100 * yearly[foreign_label] / yearly["total"]

    fig, ax1 = plt.subplots(figsize=(12, 6))
    _mark_projection_zone(ax1, end_year)
    colors = ["#e45756" if y <= ACTUAL_CUTOFF_YEAR else "#f4a582" for y in yearly.index]
    ax1.bar(yearly.index, yearly[foreign_label] / 1e6, color=colors, alpha=0.85, label="Foreign origin (M)")
    ax1.set_ylabel("Foreign origin population (millions)")
    ax1.set_xlabel("Year")

    ax2 = ax1.twinx()
    ax2.plot(
        yearly.index,
        yearly["foreign_pct"],
        color="#1f1f1f",
        marker="o",
        linewidth=2.5,
        label="Share (%)",
    )
    ax2.set_ylabel("Foreign origin share (%)")

    ax1.set_title(title, fontsize=14, fontweight="bold", pad=12)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def load_birth_data(data_dir: Path, projection: str = "scb") -> pd.DataFrame:
    if projection != "scb":
        custom = data_dir / f"birth_region_custom_{projection}.csv"
        if not custom.exists():
            raise SystemExit(
                f"Missing {custom}. Run: python project_custom.py --scenario {projection}"
            )
        return pd.read_csv(custom)

    combined = data_dir / "birth_region_combined.csv"
    if combined.exists():
        return pd.read_csv(combined)
    return pd.read_csv(data_dir / "birth_region.csv")


def load_foreign_descent_data(
    data_dir: Path,
    projection: str = "steady",
    *,
    detail: bool = False,
    rollup: bool = False,
) -> pd.DataFrame:
    """Load foreign descent actuals + projected (no official SCB long-run projection exists)."""
    if rollup:
        candidates = [
            data_dir / f"foreign_descent_detail_rollup_combined_{projection}.csv",
            data_dir / "foreign_descent_detail_rollup_actual.csv",
        ]
    elif detail:
        candidates = [
            data_dir / f"foreign_descent_detail_combined_{projection}.csv",
            data_dir / "foreign_descent_detail_actual.csv",
        ]
    else:
        candidates = [
            data_dir / f"foreign_descent_combined_{projection}.csv",
            data_dir / "foreign_descent_actual.csv",
        ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path)
    raise SystemExit(
        f"Missing foreign descent data. Run:\n"
        f"  python fetch_scb_population.py\n"
        f"  python project_custom.py --scenario {projection}"
    )


def load_background_data(data_dir: Path, projection: str = "scb") -> pd.DataFrame:
    if projection != "scb":
        for name in (f"foreign_descent_combined_{projection}.csv", f"background_custom_{projection}.csv"):
            path = data_dir / name
            if path.exists():
                return pd.read_csv(path)
    if (data_dir / "foreign_descent_actual.csv").exists():
        return pd.read_csv(data_dir / "foreign_descent_actual.csv")
    return pd.read_csv(data_dir / "background.csv")


def plot_scenario_comparison(
    data_dir: Path,
    scenarios: list[str],
    *,
    filename: Path,
    dpi: int,
    end_year: int,
    metric: str = "descent",
) -> None:
    """Overlay national foreign descent share for multiple custom scenarios."""
    meta = METRICS[metric]
    fig, ax = plt.subplots(figsize=(12, 6))
    _mark_projection_zone(ax, end_year)
    colors = plt.cm.tab10(np.linspace(0, 1, len(scenarios)))

    for color, name in zip(colors, scenarios):
        df = load_foreign_descent_data(
            data_dir,
            projection=name,
            detail=(metric == "detail"),
            rollup=(metric == "descent"),
        )
        df = df[df["year"] <= end_year]
        agg = aggregate_descent_share(df, meta["foreign_group"])
        yearly = agg.groupby("year").apply(
            lambda g: 100 * g["foreign_share"].mul(g["total"]).sum() / g["total"].sum(),
            include_groups=False,
        )
        ax.plot(yearly.index, yearly.values, label=name, color=color, linewidth=2)

    ax.set_xlabel("Year")
    ax.set_ylabel(meta["share_label"])
    ax.set_title("Custom scenario comparison — national foreign descent share", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(
    primary_df: pd.DataFrame,
    birth_df: pd.DataFrame,
    output_dir: Path,
    *,
    years: list[int],
    dpi: int,
    end_year: int = DEFAULT_END_YEAR,
    projection: str = "steady",
    data_dir: Path | None = None,
    metric: str = "descent",
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = METRICS[metric]
    primary_df = primary_df[primary_df["year"] <= end_year].copy()
    birth_df = birth_df[birth_df["year"] <= end_year].copy()

    primary_share = aggregate_descent_share(primary_df, meta["foreign_group"])
    birth_agg = aggregate_sex(birth_df)
    birth_share = foreign_share(birth_agg, "foreign_born")

    prefix = meta["file_prefix"]
    primary_share.to_csv(output_dir / f"{prefix}_share_by_age_year.csv", index=False)
    birth_share.to_csv(output_dir / "foreign_born_share_by_age_year.csv", index=False)

    has_projection = primary_df["year"].max() > ACTUAL_CUTOFF_YEAR
    if projection == "scb":
        proj_note = f" (SCB Projection 2025, through {end_year})" if has_projection else ""
    else:
        proj_note = f" (scenario: {projection}, through {end_year})" if has_projection else ""
    snapshot_years = [y for y in years if y <= end_year]
    primary_end = int(primary_df["year"].max())

    plots = [
        (
            f"{prefix}_share_by_age.png",
            lambda p: plot_share_by_age(
                primary_share,
                title=f"{meta['title']}{proj_note}",
                filename=p,
                years=[y for y in snapshot_years if y <= primary_end],
                dpi=dpi,
                end_year=min(end_year, primary_end),
                y_label=meta["share_label"],
            ),
        ),
        (
            "foreign_born_share_by_age.png",
            lambda p: plot_share_by_age(
                birth_share,
                title=f"Foreign-born only (born abroad){proj_note}",
                filename=p,
                years=snapshot_years,
                dpi=dpi,
                end_year=end_year,
                y_label="Foreign-born share (%)",
            ),
        ),
        (
            f"{prefix}_heatmap.png",
            lambda p: plot_heatmap(
                primary_share,
                title=f"Foreign descent share (%) by age and year{proj_note}",
                filename=p,
                dpi=dpi,
                end_year=min(end_year, primary_end),
            ),
        ),
        (
            "foreign_born_heatmap.png",
            lambda p: plot_heatmap(
                birth_share,
                title=f"Foreign-born share (%) by age and year{proj_note}",
                filename=p,
                dpi=dpi,
                end_year=end_year,
            ),
        ),
        (
            "cohort_tracking_foreign_born.png",
            lambda p: plot_cohort_tracking(
                birth_agg,
                "foreign_born",
                title="Cohort tracking — foreign-born share over time",
                filename=p,
                anchor_year=2000,
                cohort_ages=COHORT_AGES_2000,
                dpi=dpi,
                end_year=end_year,
            ),
        ),
        (
            "young_vs_old_gap.png",
            lambda p: plot_young_vs_old(
                birth_share,
                title=f"Generational gap — foreign-born share: children vs elderly{proj_note}",
                filename=p,
                young_max_age=15,
                old_min_age=65,
                dpi=dpi,
                end_year=end_year,
            ),
        ),
        (
            "young_vs_old_descent_gap.png",
            lambda p: plot_young_vs_old(
                primary_share,
                title=f"Generational gap — foreign descent share: children vs elderly{proj_note}",
                filename=p,
                young_max_age=15,
                old_min_age=65,
                dpi=dpi,
                end_year=min(end_year, primary_end),
            ),
        ),
        (
            "foreign_born_pyramid_2024.png",
            lambda p: plot_population_pyramid(
                birth_agg,
                "foreign_born",
                year=2024,
                title="Population pyramid by origin (actual)",
                filename=p,
                dpi=dpi,
            ),
        ),
        (
            "foreign_born_pyramid_2070.png",
            lambda p: plot_population_pyramid(
                birth_agg,
                "foreign_born",
                year=end_year if end_year in birth_agg["year"].values else birth_agg["year"].max(),
                title="Population pyramid by origin (projected)",
                filename=p,
                dpi=dpi,
            ),
        ),
        (
            f"{prefix}_national_trend.png",
            lambda p: plot_national_trend(
                aggregate_sex(primary_df),
                meta["foreign_group"]
                if meta["foreign_group"] != "foreign_descent"
                else "foreign_descent",
                title=f"Foreign descent population and national share{proj_note}",
                filename=p,
                dpi=dpi,
                end_year=min(end_year, primary_end),
            ),
        ),
        (
            "foreign_born_national_trend.png",
            lambda p: plot_national_trend(
                birth_agg,
                "foreign_born",
                title=f"Foreign-born population and national share{proj_note}",
                filename=p,
                dpi=dpi,
                end_year=end_year,
            ),
        ),
    ]

    written: list[Path] = []
    for name, draw in plots:
        path = output_dir / name
        draw(path)
        written.append(path)
        print(f"  {path}")

    if data_dir is not None:
        compare_path = output_dir / "scenario_comparison.png"
        available = sorted(data_dir.glob("foreign_descent_combined_*.csv"))
        if available:
            names = [p.stem.replace("foreign_descent_combined_", "") for p in available]
            plot_scenario_comparison(
                data_dir,
                names,
                filename=compare_path,
                dpi=dpi,
                end_year=end_year,
                metric=metric,
            )
            written.append(compare_path)
            print(f"  {compare_path}")

    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent / "data",
        help="Directory with birth_region.csv and background.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "output",
        help="Where to write PNG files",
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=DEFAULT_SNAPSHOT_YEARS,
        help="Years to overlay in the share-by-age chart",
    )
    parser.add_argument("--dpi", type=int, default=180, help="PNG resolution")
    parser.add_argument(
        "--end-year",
        type=int,
        default=DEFAULT_END_YEAR,
        help=f"Last year to plot (projections through {DEFAULT_END_YEAR})",
    )
    parser.add_argument(
        "--projection",
        default="steady",
        help="Scenario for foreign descent projections (steady, high_migration, …). Use 'scb' for birth-country only.",
    )
    parser.add_argument(
        "--metric",
        choices=list(METRICS.keys()),
        default="descent",
        help="Primary dataset: descent (default), birth, or detail",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.data_dir / "birth_region.csv").exists():
        raise SystemExit("Run fetch_scb_population.py first.")

    projection = args.projection
    print(
        f"Plotting from {args.data_dir} -> {args.output_dir} "
        f"(through {args.end_year}, metric={args.metric}, scenario={projection})"
    )

    birth_df = load_birth_data(args.data_dir, projection="scb" if projection == "scb" else projection)
    if args.metric == "birth":
        primary_df = birth_df
        projection_label = "scb" if projection == "scb" else projection
    else:
        meta = METRICS[args.metric]
        primary_df = load_foreign_descent_data(
            args.data_dir,
            projection=projection,
            detail=meta.get("use_detail", False),
            rollup=meta.get("use_rollup", False),
        )
        projection_label = projection

    paths = generate_all_plots(
        primary_df,
        birth_df,
        args.output_dir,
        years=args.years,
        dpi=args.dpi,
        end_year=args.end_year,
        projection=projection_label,
        data_dir=args.data_dir,
        metric=args.metric,
    )
    print(f"Done. Wrote {len(paths)} plots.")


if __name__ == "__main__":
    main()