"""Pallesen-style demographic decomposition for ages 0-64 by background."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_population_replacement import ACTUAL_CUTOFF_YEAR, load_foreign_descent_data
from project_custom import (
    MAX_AGE,
    Scenario,
    _age_survive,
    _apply_emigration_descent,
    _apply_immigration_descent,
    _baseline_array_groups,
    _gross_flows,
    _migration_weights,
    _mortality_rates,
    load_scenarios,
)

WORKING_AGE_MAX = 64
BASELINE_YEAR = 2002
DEFAULT_END_YEAR = 2080

GROUPS = ["swedish_descent", "foreign_descent"]
GROUP_INDEX = {g: i for i, g in enumerate(GROUPS)}

COMPONENTS = [
    ("natural_change_foreign", "Natural change, foreign descent", "#6B4423"),
    ("net_migration_foreign", "Net migration, foreign descent", "#E8A76B"),
    ("net_migration_swedish", "Net migration, Swedish descent", "#7EB8C9"),
    ("natural_change_swedish", "Natural change, Swedish descent", "#2D5A6B"),
]


@dataclass
class AnnualFlows:
    year: int
    natural_change_foreign: float
    net_migration_foreign: float
    natural_change_swedish: float
    net_migration_swedish: float
    series: str


def _pop_0_64(pop: np.ndarray) -> np.ndarray:
    """Total 0-64 population by group (summed over sex)."""
    return pop[:, :, : WORKING_AGE_MAX + 1].sum(axis=(0, 2))


def _deaths_0_64(pop: np.ndarray, mortality: np.ndarray) -> np.ndarray:
    deaths = np.zeros(len(GROUPS))
    for gi in range(len(GROUPS)):
        for age in range(WORKING_AGE_MAX + 1):
            deaths[gi] += pop[:, gi, age].sum() * mortality[age]
    return deaths


def _aging_out_0_64(pop: np.ndarray, mortality: np.ndarray) -> np.ndarray:
    """Survivors at age 64 who leave the 0-64 band."""
    out = np.zeros(len(GROUPS))
    for gi in range(len(GROUPS)):
        out[gi] += pop[:, gi, WORKING_AGE_MAX].sum() * (1 - mortality[WORKING_AGE_MAX])
    return out


def _births_foreign_descent_step(
    pop: np.ndarray, scenario: Scenario, births_total: float
) -> tuple[float, float]:
    women = pop[1, :, 15:50].sum()
    fd_women = pop[1, 1, 15:50].sum()
    fd_share = fd_women / women if women > 0 else 0.34
    fert = scenario.foreign_background_fertility_multiplier
    fd_birth_share = (fd_share * fert) / (fd_share * fert + (1 - fd_share))

    abroad_births = births_total * scenario.foreign_born_share_at_birth
    domestic_births = births_total - abroad_births
    fd_domestic = domestic_births * fd_birth_share
    sd_domestic = domestic_births - fd_domestic
    return abroad_births + fd_domestic, sd_domestic


def _migration_0_64(imm_total: float, emi_total: float, imm_w: np.ndarray, emi_w: np.ndarray) -> tuple[float, float]:
    imm_064 = imm_total * imm_w[: WORKING_AGE_MAX + 1].sum()
    emi_064 = emi_total * emi_w[: WORKING_AGE_MAX + 1].sum()
    return imm_064, emi_064


def _stock_array_from_df(df: pd.DataFrame, year: int) -> np.ndarray:
    return _baseline_array_groups(df, year, GROUPS)


def _infer_flows_from_stocks(
    pop_prev: np.ndarray,
    pop_curr_observed: np.ndarray,
    mortality: np.ndarray,
    scenario: Scenario,
    births_total: float,
    imm_total: float,
    emi_total: float,
    imm_w: np.ndarray,
    emi_w: np.ndarray,
    *,
    year: int,
) -> AnnualFlows:
    """Attribute year-on-year 0-64 stock change to natural change and net migration."""
    deaths = _deaths_0_64(pop_prev, mortality)
    aging_out = _aging_out_0_64(pop_prev, mortality)
    births_fd, births_sd = _births_foreign_descent_step(pop_prev, scenario, births_total)

    p_prev = _pop_0_64(pop_prev)
    p_curr = _pop_0_64(pop_curr_observed)
    delta = p_curr - p_prev

    imm_064, emi_064 = _migration_0_64(imm_total, emi_total, imm_w, emi_w)
    # Immigration overwhelmingly adds foreign-descent stock; emigration splits by group share.
    stock_064 = p_prev.sum() or 1.0
    fd_share = p_prev[1] / stock_064
    emi_fd = emi_064 * min(1.0, fd_share * 1.15)
    emi_sd = emi_064 - emi_fd

    # Natural change in 0-64 includes births, deaths, and aging out at 65 (Pallesen/CBS style).
    natural = np.array(
        [
            births_sd - deaths[0] - aging_out[0],
            births_fd - deaths[1] - aging_out[1],
        ]
    )
    net_mig = np.zeros(2)
    net_mig[1] = imm_064 - emi_fd
    net_mig[0] = -emi_sd

    residual = delta - natural - net_mig
    net_mig[1] += residual[1]
    net_mig[0] += residual[0]

    return AnnualFlows(
        year=year,
        natural_change_foreign=natural[1],
        net_migration_foreign=net_mig[1],
        natural_change_swedish=natural[0],
        net_migration_swedish=net_mig[0],
        series="actual",
    )


def _model_step_flows(
    pop: np.ndarray,
    mortality: np.ndarray,
    scenario: Scenario,
    *,
    year: int,
    years_out: int,
    series: str,
) -> tuple[np.ndarray, AnnualFlows]:
    births_total = scenario.annual_births * (1 + scenario.birth_trend_per_year) ** years_out
    imm_total, emi_total = _gross_flows(scenario)
    imm_w, emi_w = _migration_weights(scenario)

    deaths = _deaths_0_64(pop, mortality)
    aging_out = _aging_out_0_64(pop, mortality)
    births_fd, births_sd = _births_foreign_descent_step(pop, scenario, births_total)
    imm_064, emi_064 = _migration_0_64(imm_total, emi_total, imm_w, emi_w)

    p_prev = _pop_0_64(pop)
    new_pop = _age_survive(pop, mortality)

    boy_share = 0.512
    new_pop[0, 1, 0] += births_fd * boy_share
    new_pop[1, 1, 0] += births_fd * (1 - boy_share)
    new_pop[0, 0, 0] += births_sd * boy_share
    new_pop[1, 0, 0] += births_sd * (1 - boy_share)

    pop_before_emi = new_pop.copy()
    _apply_emigration_descent(new_pop, emi_total, emi_w, foreign_indices=[1])
    emi_fd = _pop_0_64(pop_before_emi)[1] - _pop_0_64(new_pop)[1]
    emi_sd = _pop_0_64(pop_before_emi)[0] - _pop_0_64(new_pop)[0]

    pop_before_imm = new_pop.copy()
    _apply_immigration_descent(new_pop, imm_total, imm_w, target_group=1)
    imm_fd = _pop_0_64(new_pop)[1] - _pop_0_64(pop_before_imm)[1]

    natural = np.array(
        [
            births_sd - deaths[0] - aging_out[0],
            births_fd - deaths[1] - aging_out[1],
        ]
    )
    net_mig = np.array([-emi_sd, imm_fd - emi_fd])

    delta = _pop_0_64(new_pop) - p_prev
    residual = delta - natural - net_mig
    net_mig[1] += residual[1]
    net_mig[0] += residual[0]

    flows = AnnualFlows(
        year=year,
        natural_change_foreign=natural[1],
        net_migration_foreign=net_mig[1],
        natural_change_swedish=natural[0],
        net_migration_swedish=net_mig[0],
        series=series,
    )
    return np.maximum(new_pop, 0), flows


def compute_decomposition(
    descent_df: pd.DataFrame,
    scenario: Scenario,
    *,
    baseline_year: int = BASELINE_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    projection_start: int = ACTUAL_CUTOFF_YEAR + 1,
) -> pd.DataFrame:
    """Build annual and cumulative 0-64 flow components (% of baseline population)."""
    actual = descent_df[descent_df.get("series", "actual") == "actual"].copy()
    projected = descent_df[descent_df.get("series", "projected") == "projected"].copy()
    if "series" not in descent_df.columns:
        actual = descent_df[descent_df["year"] <= ACTUAL_CUTOFF_YEAR].copy()
        projected = descent_df[descent_df["year"] > ACTUAL_CUTOFF_YEAR].copy()

    mortality = _mortality_rates(actual, ACTUAL_CUTOFF_YEAR, scenario)
    imm_w, emi_w = _migration_weights(scenario)

    baseline_pop = _pop_0_64(_stock_array_from_df(actual, baseline_year)).sum()
    if baseline_pop <= 0:
        raise ValueError(f"No 0-64 population in baseline year {baseline_year}")

    years = list(range(baseline_year + 1, end_year + 1))
    records: list[dict] = []

    cum = {key: 0.0 for key, _, _ in COMPONENTS}
    prev_year = baseline_year
    pop_model = _stock_array_from_df(actual, baseline_year)

    for year in years:
        years_out = max(0, year - projection_start)
        if year <= ACTUAL_CUTOFF_YEAR and year in actual["year"].values:
            pop_curr = _stock_array_from_df(actual, year)
            flows = _infer_flows_from_stocks(
                _stock_array_from_df(actual, prev_year),
                pop_curr,
                mortality,
                scenario,
                scenario.annual_births,
                *_gross_flows(scenario),
                imm_w,
                emi_w,
                year=year,
            )
            pop_model = pop_curr
        else:
            pop_model, flows = _model_step_flows(
                pop_model,
                mortality,
                scenario,
                year=year,
                years_out=years_out,
                series="projected",
            )

        row = {"year": year, "series": flows.series}
        for key, _, _ in COMPONENTS:
            annual = getattr(flows, key)
            cum[key] += annual
            row[f"{key}_annual"] = annual
            row[f"{key}_cumulative_pct"] = 100 * cum[key] / baseline_pop
        records.append(row)
        prev_year = year

    out = pd.DataFrame(records)
    out.attrs["baseline_year"] = baseline_year
    out.attrs["baseline_pop_0_64"] = baseline_pop
    return out


def plot_pallesen_decomposition(
    decomp: pd.DataFrame,
    *,
    output_path: Path,
    title: str = "Demographic change in Sweden",
    subtitle: str = "Data: Statistics Sweden (SCB) · Foreign descent incl. 2nd generation",
    dpi: int = 180,
    projection_year: int = ACTUAL_CUTOFF_YEAR,
) -> Path:
    """Stacked area chart matching the Netherlands Pallesen style."""
    years = decomp["year"].to_numpy()
    nat_f = decomp["natural_change_foreign_cumulative_pct"].to_numpy()
    mig_f = decomp["net_migration_foreign_cumulative_pct"].to_numpy()
    mig_s = decomp["net_migration_swedish_cumulative_pct"].to_numpy()
    nat_s = decomp["natural_change_swedish_cumulative_pct"].to_numpy()

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_facecolor("#fafafa")
    fig.patch.set_facecolor("white")

    # Positive stack: natural (bottom), migration (top)
    pos_nat = nat_f
    pos_mig = nat_f + mig_f
    # Negative stack: migration swedish (near zero), natural swedish (bottom)
    neg_mig = mig_s
    neg_nat = mig_s + nat_s

    ax.fill_between(years, 0, pos_nat, color="#6B4423", alpha=0.92, linewidth=0)
    ax.fill_between(years, pos_nat, pos_mig, color="#E8A76B", alpha=0.92, linewidth=0)
    ax.fill_between(years, 0, neg_mig, color="#7EB8C9", alpha=0.92, linewidth=0)
    ax.fill_between(years, neg_mig, neg_nat, color="#2D5A6B", alpha=0.92, linewidth=0)

    ymax = float(np.nanmax(pos_mig))
    ymin = float(np.nanmin(neg_nat))
    span = max(ymax, abs(ymin), 10)
    tick_step = 20 if span <= 80 else 25 if span <= 120 else 50
    y_upper = int(np.ceil((ymax + tick_step * 0.15) / tick_step) * tick_step)
    y_lower = -int(np.ceil((abs(ymin) + tick_step * 0.15) / tick_step) * tick_step)
    y_ticks = list(range(y_lower, y_upper + 1, tick_step))
    if 0 not in y_ticks:
        y_ticks.append(0)
        y_ticks.sort()

    ax.axhline(0, color="#333333", linewidth=0.8)
    baseline = int(decomp.attrs.get("baseline_year", years.min() - 1))
    ax.set_xlim(baseline, years.max())
    ax.set_ylim(y_lower, y_upper)
    ax.set_yticks(y_ticks)

    if projection_year in years:
        ax.axvline(projection_year, color="#666666", linestyle=":", linewidth=1.2)
        ax.text(
            projection_year + 0.4,
            y_upper * 0.92,
            "projection →",
            fontsize=9,
            color="#555555",
            va="top",
        )
    ax.set_xlabel("")
    ax.set_ylabel("Cumulative change, % of population 0–64")
    ax.set_title(title, fontsize=15, fontweight="bold", loc="left", pad=16)
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color="#555555")

    ax.grid(True, axis="y", color="#dddddd", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in COMPONENTS
    ]
    labels = [label for _, label, _ in COMPONENTS]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def run_decomposition(
    data_dir: Path,
    *,
    scenario_name: str = "steady",
    output_dir: Path | None = None,
    end_year: int = DEFAULT_END_YEAR,
) -> tuple[pd.DataFrame, Path]:
    output_dir = output_dir or Path(__file__).parent / "output"
    scenarios = load_scenarios()
    if scenario_name not in scenarios:
        raise SystemExit(f"Unknown scenario '{scenario_name}'")

    descent_df = load_foreign_descent_data(data_dir, projection=scenario_name, rollup=True)
    decomp = compute_decomposition(descent_df, scenarios[scenario_name], end_year=end_year)

    csv_path = output_dir / f"demographic_decomposition_{scenario_name}.csv"
    decomp.to_csv(csv_path, index=False)

    png_path = plot_pallesen_decomposition(
        decomp,
        output_path=output_dir / f"demographic_decomposition_{scenario_name}.png",
    )
    return decomp, png_path