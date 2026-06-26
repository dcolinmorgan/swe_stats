"""Shared helpers for merging SCB actuals and population projections."""

from __future__ import annotations

import pandas as pd

PROJECTION_START_YEAR = 2025
DEFAULT_END_YEAR = 2070


def normalize_age(age: pd.Series) -> pd.Series:
    return age.replace({"100+": 100, "105+": 100}).astype(int)


def collapse_upper_ages(df: pd.DataFrame, max_age: int = 100) -> pd.DataFrame:
    """Bucket ages above max_age (e.g. 100, 105+) into a single max_age group."""
    out = df.copy()
    out["age"] = normalize_age(out["age"])
    out.loc[out["age"] > max_age, "age"] = max_age
    keys = [c for c in out.columns if c not in ("count",) and out[c].notna().any()]
    return out.groupby(keys, as_index=False, dropna=False)["count"].sum()


def combine_actual_and_projected(
    actual: pd.DataFrame,
    projected: pd.DataFrame,
    *,
    actual_through: int = 2024,
    projected_from: int = PROJECTION_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
) -> pd.DataFrame:
    """Merge historical stock data with SCB projection vintages."""
    actual = collapse_upper_ages(actual.copy())
    actual = actual[actual["year"] <= actual_through].copy()
    actual["series"] = "actual"

    projected = collapse_upper_ages(projected.copy())
    projected = projected[(projected["year"] >= projected_from) & (projected["year"] <= end_year)].copy()
    projected["series"] = "projected"

    combined = pd.concat([actual, projected], ignore_index=True)
    combined = combined.sort_values(["year", "age", "group", "sex"]).reset_index(drop=True)
    return combined