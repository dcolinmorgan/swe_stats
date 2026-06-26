#!/usr/bin/env python3
"""
Custom population projections by origin (born in Sweden / foreign-born).

Cohort-component model with SCB-calibrated migration age profiles (TAB6579):
  1. Age surviving population one year
  2. Apply age-specific mortality
  3. Add births (split by country of birth)
  4. Add gross immigration by age (children, working age, etc.)
  5. Subtract gross emigration by age (weighted toward foreign-born stock)

Also projects foreign *background* (includes 2nd generation born in Sweden).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from foreign_descent import DETAIL_MAP, build_combined, rollup_detail_to_descent
from population_data import DEFAULT_END_YEAR, PROJECTION_START_YEAR, combine_actual_and_projected
from scb_flow_profiles import get_flow_profiles

DETAIL_GROUPS = list(DETAIL_MAP.values())
FERTILITY_WEIGHTS = {
    "foreign_born": 1.12,
    "born_sweden_two_foreign_parents": 1.10,
    "born_sweden_mixed_parents": 1.06,
    "swedish_descent": 1.0,
}
GROUP_INDEX = {g: i for i, g in enumerate(DETAIL_GROUPS)}

DATA_DIR = Path(__file__).parent / "data"
SCENARIOS_PATH = Path(__file__).parent / "scenarios.json"
MAX_AGE = 100


@dataclass
class Scenario:
    name: str
    description: str = ""
    annual_births: float = 99_000
    foreign_born_share_at_birth: float = 0.0075
    annual_deaths: float = 98_000
    annual_net_migration: float = 75_000
    annual_gross_immigration: float | None = None
    annual_gross_emigration: float | None = None
    foreign_born_share_of_immigrants: float = 0.88
    mortality_multiplier: float = 1.0
    migration_multiplier: float = 1.0
    migration_age_profile: str = "scb"  # scb | young | flat
    birth_trend_per_year: float = 0.0
    foreign_background_fertility_multiplier: float = 1.08

    @classmethod
    def from_dict(cls, name: str, data: dict) -> Scenario:
        return cls(
            name=name,
            description=data.get("description", ""),
            annual_births=data.get("annual_births", 99_000),
            foreign_born_share_at_birth=data.get("foreign_born_share_at_birth", 0.0075),
            annual_deaths=data.get("annual_deaths", 98_000),
            annual_net_migration=data.get("annual_net_migration", 75_000),
            annual_gross_immigration=data.get("annual_gross_immigration"),
            annual_gross_emigration=data.get("annual_gross_emigration"),
            foreign_born_share_of_immigrants=data.get(
                "foreign_born_share_of_immigrants",
                data.get("foreign_born_share_of_net_migration", 0.88),
            ),
            mortality_multiplier=data.get("mortality_multiplier", 1.0),
            migration_multiplier=data.get("migration_multiplier", 1.0),
            migration_age_profile=data.get("migration_age_profile", "scb"),
            birth_trend_per_year=data.get("birth_trend_per_year", 0.0),
            foreign_background_fertility_multiplier=data.get("foreign_background_fertility_multiplier", 1.08),
        )


def load_scenarios(path: Path = SCENARIOS_PATH) -> dict[str, Scenario]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {name: Scenario.from_dict(name, cfg) for name, cfg in raw.items() if cfg.get("source") != "scb"}


def _gross_flows(scenario: Scenario) -> tuple[float, float]:
    mult = scenario.migration_multiplier
    if scenario.annual_gross_immigration is not None and scenario.annual_gross_emigration is not None:
        return scenario.annual_gross_immigration * mult, scenario.annual_gross_emigration * mult

    net = scenario.annual_net_migration * mult
    # Derive gross flows preserving typical Sweden I/E ratio (~116k / 41k)
    imm = net * 116_000 / (116_000 - 41_000)
    emi = imm - net
    return imm, emi


def _migration_weights(scenario: Scenario) -> tuple[np.ndarray, np.ndarray]:
    imm_w, emi_w = get_flow_profiles()

    if scenario.migration_age_profile == "flat":
        imm_w = np.ones(MAX_AGE + 1) / (MAX_AGE + 1)
        emi_w = imm_w.copy()
    elif scenario.migration_age_profile == "young":
        custom = np.zeros(MAX_AGE + 1)
        for age in range(MAX_AGE + 1):
            if 20 <= age <= 35:
                custom[age] = 1.0
            elif 15 <= age < 20 or 35 < age <= 45:
                custom[age] = 0.4
            elif age < 15:
                custom[age] = 0.15
            else:
                custom[age] = 0.05
        imm_w = custom / custom.sum()
        emi_w = imm_w.copy()

    return imm_w, emi_w


def _baseline_array(df: pd.DataFrame, year: int) -> np.ndarray:
    sexes = ["men", "women"]
    groups = ["born_in_sweden", "foreign_born"]
    arr = np.zeros((2, 2, MAX_AGE + 1), dtype=float)
    snap = df[df["year"] == year]
    for si, sex in enumerate(sexes):
        for gi, group in enumerate(groups):
            sub = snap[(snap["sex"] == sex) & (snap["group"] == group)]
            for _, row in sub.iterrows():
                age = int(min(row["age"], MAX_AGE))
                arr[si, gi, age] += row["count"]
    return arr


def _baseline_array_groups(df: pd.DataFrame, year: int, groups: list[str]) -> np.ndarray:
    sexes = ["men", "women"]
    arr = np.zeros((2, len(groups), MAX_AGE + 1), dtype=float)
    snap = df[df["year"] == year]
    for si, sex in enumerate(sexes):
        for gi, group in enumerate(groups):
            sub = snap[(snap["sex"] == sex) & (snap["group"] == group)]
            for _, row in sub.iterrows():
                age = int(min(row["age"], MAX_AGE))
                arr[si, gi, age] += row["count"]
    return arr


def _domestic_birth_split(pop: np.ndarray, groups: list[str]) -> np.ndarray:
    """Share of domestic births (born in Sweden) by descent group, from fertile women 15-49."""
    weights = np.array([FERTILITY_WEIGHTS[g] for g in groups])
    fertile = np.array([pop[1, gi, 15:50].sum() for gi in range(len(groups))])
    weighted = weights * fertile
    total = weighted.sum()
    if total <= 0:
        return np.ones(len(groups)) / len(groups)
    return weighted / total


def _mortality_rates(df: pd.DataFrame, base_year: int, scenario: Scenario) -> np.ndarray:
    snap = df[df["year"] == base_year]
    total_by_age = snap.groupby("age")["count"].sum()
    rates = np.zeros(MAX_AGE + 1)
    life_shape = np.exp((np.arange(MAX_AGE + 1) - 85) / 8)
    life_shape = np.clip(life_shape, 0.0001, None)
    weights = total_by_age.reindex(range(MAX_AGE + 1), fill_value=0).to_numpy() * life_shape
    weights_sum = weights.sum() or 1.0
    death_alloc = scenario.annual_deaths * scenario.mortality_multiplier * weights / weights_sum
    for age in range(MAX_AGE + 1):
        pop = total_by_age.get(age, 0)
        rates[age] = min(0.95, death_alloc[age] / pop) if pop > 0 else 0.0
    return rates


def _array_to_df(
    arr: np.ndarray,
    year: int,
    *,
    groups: list[str],
    series: str = "projected",
    scenario: str,
) -> pd.DataFrame:
    sexes = ["men", "women"]
    rows = []
    for si, sex in enumerate(sexes):
        for gi, group in enumerate(groups):
            for age in range(MAX_AGE + 1):
                count = int(round(arr[si, gi, age]))
                if count <= 0:
                    continue
                rows.append(
                    {
                        "region": "00",
                        "age": age,
                        "sex": sex,
                        "group": group,
                        "year": year,
                        "count": count,
                        "series": series,
                        "scenario": scenario,
                    }
                )
    return pd.DataFrame(rows)


def _age_survive(pop: np.ndarray, mortality: np.ndarray) -> np.ndarray:
    new_pop = np.zeros_like(pop)
    for si in range(2):
        for gi in range(pop.shape[1]):
            for age in range(MAX_AGE):
                survivors = pop[si, gi, age] * (1 - mortality[age])
                new_pop[si, gi, age + 1] += survivors
            survivors = pop[si, gi, MAX_AGE] * (1 - mortality[MAX_AGE])
            new_pop[si, gi, MAX_AGE] += survivors
    return new_pop


def _apply_immigration(pop: np.ndarray, imm_total: float, imm_w: np.ndarray, fb_share: float) -> None:
    boy_share = 0.512
    for age in range(MAX_AGE + 1):
        flow = imm_total * imm_w[age]
        pop[0, 1, age] += flow * boy_share * fb_share
        pop[1, 1, age] += flow * (1 - boy_share) * fb_share
        pop[0, 0, age] += flow * boy_share * (1 - fb_share)
        pop[1, 0, age] += flow * (1 - boy_share) * (1 - fb_share)


def _apply_emigration(pop: np.ndarray, emi_total: float, emi_w: np.ndarray) -> None:
    for age in range(MAX_AGE + 1):
        flow = emi_total * emi_w[age]
        total_at_age = pop[:, :, age].sum()
        if total_at_age <= 0:
            continue
        fb_share = pop[:, 1, age].sum() / total_at_age
        remove_fb = flow * fb_share
        remove_se = flow * (1 - fb_share)
        fb_stock = pop[:, 1, age].sum()
        se_stock = pop[:, 0, age].sum()
        if fb_stock > 0:
            pop[:, 1, age] *= max(0, 1 - remove_fb / fb_stock)
        if se_stock > 0:
            pop[:, 0, age] *= max(0, 1 - remove_se / se_stock)


def project_birth_region(
    actual_df: pd.DataFrame,
    scenario: Scenario,
    *,
    start_year: int = PROJECTION_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    base_year: int = 2024,
) -> pd.DataFrame:
    pop = _baseline_array(actual_df, base_year)
    mortality = _mortality_rates(actual_df, base_year, scenario)
    imm_w, emi_w = _migration_weights(scenario)
    frames = []

    for year in range(start_year, end_year + 1):
        years_out = year - start_year
        births_total = scenario.annual_births * (1 + scenario.birth_trend_per_year) ** years_out
        imm_total, emi_total = _gross_flows(scenario)

        fb_births = births_total * scenario.foreign_born_share_at_birth
        se_births = births_total - fb_births

        new_pop = _age_survive(pop, mortality)

        boy_share = 0.512
        new_pop[0, 0, 0] += se_births * boy_share
        new_pop[1, 0, 0] += se_births * (1 - boy_share)
        new_pop[0, 1, 0] += fb_births * boy_share
        new_pop[1, 1, 0] += fb_births * (1 - boy_share)

        _apply_emigration(new_pop, emi_total, emi_w)
        _apply_immigration(new_pop, imm_total, imm_w, scenario.foreign_born_share_of_immigrants)

        pop = np.maximum(new_pop, 0)
        frames.append(_array_to_df(pop, year, groups=["born_in_sweden", "foreign_born"], scenario=scenario.name))

    return pd.concat(frames, ignore_index=True)


def project_foreign_descent(
    actual_df: pd.DataFrame,
    scenario: Scenario,
    *,
    start_year: int = PROJECTION_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    base_year: int = 2024,
) -> pd.DataFrame:
    """Project foreign descent (rough): born abroad or ≥1 foreign-born parent."""
    groups = ["swedish_descent", "foreign_descent"]
    pop = _baseline_array_groups(actual_df, base_year, groups)
    mortality = _mortality_rates(actual_df, base_year, scenario)
    imm_w, emi_w = _migration_weights(scenario)
    frames = []

    for year in range(start_year, end_year + 1):
        years_out = year - start_year
        births_total = scenario.annual_births * (1 + scenario.birth_trend_per_year) ** years_out
        imm_total, emi_total = _gross_flows(scenario)

        women = pop[1, :, 15:50].sum()
        fd_women = pop[1, 1, 15:50].sum()
        fd_share = fd_women / women if women > 0 else 0.34
        fert = scenario.foreign_background_fertility_multiplier
        fd_birth_share = (fd_share * fert) / (fd_share * fert + (1 - fd_share))

        abroad_births = births_total * scenario.foreign_born_share_at_birth
        domestic_births = births_total - abroad_births
        fd_domestic = domestic_births * fd_birth_share
        sd_domestic = domestic_births - fd_domestic

        new_pop = _age_survive(pop, mortality)
        boy_share = 0.512
        new_pop[0, 1, 0] += abroad_births * boy_share
        new_pop[1, 1, 0] += abroad_births * (1 - boy_share)
        new_pop[0, 1, 0] += fd_domestic * boy_share
        new_pop[1, 1, 0] += fd_domestic * (1 - boy_share)
        new_pop[0, 0, 0] += sd_domestic * boy_share
        new_pop[1, 0, 0] += sd_domestic * (1 - boy_share)

        _apply_emigration_descent(new_pop, emi_total, emi_w, foreign_indices=[1])
        _apply_immigration_descent(new_pop, imm_total, imm_w, target_group=1)

        pop = np.maximum(new_pop, 0)
        frames.append(_array_to_df(pop, year, groups=groups, scenario=scenario.name))

    return pd.concat(frames, ignore_index=True)


def _apply_immigration_descent(pop: np.ndarray, imm_total: float, imm_w: np.ndarray, target_group: int) -> None:
    boy_share = 0.512
    for age in range(MAX_AGE + 1):
        flow = imm_total * imm_w[age]
        pop[0, target_group, age] += flow * boy_share
        pop[1, target_group, age] += flow * (1 - boy_share)


def _apply_emigration_descent(
    pop: np.ndarray, emi_total: float, emi_w: np.ndarray, foreign_indices: list[int]
) -> None:
    for age in range(MAX_AGE + 1):
        flow = emi_total * emi_w[age]
        total_at_age = pop[:, :, age].sum()
        if total_at_age <= 0:
            continue
        fd_stock = sum(pop[:, gi, age].sum() for gi in foreign_indices)
        fd_share = fd_stock / total_at_age
        remove_fd = flow * min(1.0, fd_share * 1.15)
        remove_sd = flow - remove_fd
        sd_stock = total_at_age - fd_stock
        if fd_stock > 0:
            fd_frac = min(1.0, remove_fd / fd_stock)
            for gi in foreign_indices:
                pop[:, gi, age] *= 1 - fd_frac
        if sd_stock > 0:
            sd_frac = min(1.0, remove_sd / sd_stock)
            for gi in range(pop.shape[1]):
                if gi not in foreign_indices:
                    pop[:, gi, age] *= 1 - sd_frac


def project_foreign_descent_detail(
    actual_df: pd.DataFrame,
    scenario: Scenario,
    *,
    start_year: int = PROJECTION_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    base_year: int = 2024,
) -> pd.DataFrame:
    """Project four-category descent (CBS-style origin groups)."""
    pop = _baseline_array_groups(actual_df, base_year, DETAIL_GROUPS)
    mortality = _mortality_rates(actual_df, base_year, scenario)
    imm_w, emi_w = _migration_weights(scenario)
    domestic_groups = DETAIL_GROUPS[1:]
    foreign_indices = [0, 1, 2]
    frames = []

    for year in range(start_year, end_year + 1):
        years_out = year - start_year
        births_total = scenario.annual_births * (1 + scenario.birth_trend_per_year) ** years_out
        imm_total, emi_total = _gross_flows(scenario)

        abroad_births = births_total * scenario.foreign_born_share_at_birth
        domestic_births = births_total - abroad_births
        domestic_split = _domestic_birth_split(pop, domestic_groups)

        new_pop = _age_survive(pop, mortality)
        boy_share = 0.512

        new_pop[0, 0, 0] += abroad_births * boy_share
        new_pop[1, 0, 0] += abroad_births * (1 - boy_share)

        for gi, group in enumerate(domestic_groups, start=1):
            births_g = domestic_births * domestic_split[gi - 1]
            new_pop[0, gi, 0] += births_g * boy_share
            new_pop[1, gi, 0] += births_g * (1 - boy_share)

        _apply_emigration_descent(new_pop, emi_total, emi_w, foreign_indices=foreign_indices)
        _apply_immigration_descent(new_pop, imm_total, imm_w, target_group=0)

        pop = np.maximum(new_pop, 0)
        frames.append(_array_to_df(pop, year, groups=DETAIL_GROUPS, scenario=scenario.name))

    return pd.concat(frames, ignore_index=True)


def build_combined_custom(
    actual_df: pd.DataFrame,
    projected_df: pd.DataFrame,
    scenario_name: str,
    end_year: int = DEFAULT_END_YEAR,
) -> pd.DataFrame:
    combined = combine_actual_and_projected(actual_df, projected_df, end_year=end_year)
    combined["scenario"] = scenario_name
    return combined


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="steady", help="Scenario name from scenarios.json")
    parser.add_argument("--list-scenarios", action="store_true")
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--annual-births", type=float, default=None)
    parser.add_argument("--annual-deaths", type=float, default=None)
    parser.add_argument("--annual-net-migration", type=float, default=None)
    parser.add_argument("--annual-gross-immigration", type=float, default=None)
    parser.add_argument("--annual-gross-emigration", type=float, default=None)
    parser.add_argument("--migration-multiplier", type=float, default=None)
    return parser.parse_args()


def _print_young_stats(df: pd.DataFrame, year: int, group: str) -> None:
    snap = df[df["year"] == year]
    young = snap[snap["age"] < 15]
    total = young["count"].sum()
    share = young[young["group"] == group]["count"].sum() / total * 100 if total else 0
    tag = "proj" if year > 2024 else "actual"
    print(f"  {year} ({tag}) ages 0-14 {group}: {share:.1f}%")


def main() -> None:
    args = parse_args()
    scenarios = load_scenarios()

    if args.list_scenarios:
        for name, sc in scenarios.items():
            print(f"{name}: {sc.description}")
        return

    if args.scenario not in scenarios:
        raise SystemExit(f"Unknown scenario '{args.scenario}'. Use --list-scenarios.")

    scenario = scenarios[args.scenario]
    for attr, arg in [
        ("annual_births", args.annual_births),
        ("annual_deaths", args.annual_deaths),
        ("annual_net_migration", args.annual_net_migration),
        ("annual_gross_immigration", args.annual_gross_immigration),
        ("annual_gross_emigration", args.annual_gross_emigration),
        ("migration_multiplier", args.migration_multiplier),
    ]:
        if arg is not None:
            setattr(scenario, attr, arg)

    actual_path = DATA_DIR / "birth_region.csv"
    descent_path = DATA_DIR / "foreign_descent_actual.csv"
    descent_detail_path = DATA_DIR / "foreign_descent_detail_actual.csv"
    if not actual_path.exists() or not descent_path.exists():
        raise SystemExit("Run fetch_scb_population.py first.")

    actual_df = pd.read_csv(actual_path)
    descent_df = pd.read_csv(descent_path)

    projected = project_birth_region(actual_df, scenario, end_year=args.end_year)
    combined = build_combined_custom(actual_df, projected, scenario.name, end_year=args.end_year)

    out = args.output or DATA_DIR / f"birth_region_custom_{scenario.name}.csv"
    projected.to_csv(DATA_DIR / f"projection_custom_{scenario.name}.csv", index=False)
    combined.to_csv(out, index=False)

    descent_proj = project_foreign_descent(descent_df, scenario, end_year=args.end_year)
    descent_combined = build_combined(descent_df, descent_proj, end_year=args.end_year, scenario=scenario.name)
    descent_out = DATA_DIR / f"foreign_descent_combined_{scenario.name}.csv"
    descent_combined.to_csv(descent_out, index=False)
    _print_young_stats(descent_combined, args.end_year, "foreign_descent")

    if descent_detail_path.exists():
        detail_df = pd.read_csv(descent_detail_path)
        detail_proj = project_foreign_descent_detail(detail_df, scenario, end_year=args.end_year)
        detail_combined = build_combined(
            detail_df,
            detail_proj,
            end_year=args.end_year,
            scenario=scenario.name,
            metric="foreign_descent_detail",
        )
        detail_out = DATA_DIR / f"foreign_descent_detail_combined_{scenario.name}.csv"
        detail_combined.to_csv(detail_out, index=False)

        rollup_combined = build_combined(
            rollup_detail_to_descent(detail_df),
            rollup_detail_to_descent(detail_proj),
            end_year=args.end_year,
            scenario=scenario.name,
            metric="foreign_descent_detail_rollup",
        )
        rollup_out = DATA_DIR / f"foreign_descent_detail_rollup_combined_{scenario.name}.csv"
        rollup_combined.to_csv(rollup_out, index=False)
        _print_young_stats(rollup_combined, args.end_year, "foreign_descent")

    # Legacy filenames
    descent_combined.to_csv(DATA_DIR / f"background_custom_{scenario.name}.csv", index=False)

    for year in [2024, 2030, 2040, 2050, 2060, args.end_year]:
        snap = combined[combined["year"] == year]
        if snap.empty:
            continue
        total = snap["count"].sum()
        fb = snap[snap["group"] == "foreign_born"]["count"].sum()
        tag = "proj" if year > 2024 else "actual"
        print(f"  {year} ({tag}): {total/1e6:.2f}M total, {100*fb/total:.1f}% foreign-born")

    _print_young_stats(combined, args.end_year, "foreign_born")

    imm, emi = _gross_flows(scenario)
    print(f"\nScenario '{scenario.name}': {scenario.description}")
    print(f"  Gross immigration/emigration: {imm:,.0f} / {emi:,.0f} (net {imm-emi:,.0f})")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()