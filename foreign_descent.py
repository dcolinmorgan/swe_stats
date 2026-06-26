"""Foreign descent datasets — SCB background classifications (incl. 2nd generation)."""

from __future__ import annotations

import pandas as pd

from population_data import DEFAULT_END_YEAR, combine_actual_and_projected

# Canonical output columns for saved CSVs
STANDARD_COLUMNS = ["region", "age", "sex", "group", "year", "count", "series", "scenario", "metric"]

# TAB4825 rough division
ROUGH_MAP = {"1": "foreign_descent", "2": "swedish_descent"}

# TAB4824 detailed division (CBS/Netherlands-style origin categories)
DETAIL_MAP = {
    "08": "foreign_born",
    "4": "born_sweden_two_foreign_parents",
    "5": "born_sweden_mixed_parents",
    "6": "swedish_descent",
}

FOREIGN_DESCENT_DETAIL_GROUPS = {
    "foreign_born",
    "born_sweden_two_foreign_parents",
    "born_sweden_mixed_parents",
}

DESCENT_METRIC_LABEL = "Foreign descent share (%)"
DESCENT_CHART_TITLE = "Population replacement in Sweden — foreign descent share by age"


def is_foreign_descent_group(group: str) -> bool:
    return group in ("foreign_descent", *FOREIGN_DESCENT_DETAIL_GROUPS)


def foreign_descent_label(group_col: str = "rough") -> str:
    return "foreign_descent" if group_col == "rough" else "foreign_born"


def normalize_rough(df: pd.DataFrame) -> pd.DataFrame:
    """TAB4825 -> foreign_descent / swedish_descent."""
    out = df.copy()
    if "background" in out.columns:
        code_col = "background"
    elif "UtlBakgrund" in out.columns:
        code_col = "UtlBakgrund"
    else:
        code_col = None

    if "group" not in out.columns and code_col:
        out["group"] = out[code_col].astype(str).map(ROUGH_MAP)
    elif out["group"].isin(["foreign_background", "swedish_background"]).any():
        out["group"] = out["group"].replace(
            {"foreign_background": "foreign_descent", "swedish_background": "swedish_descent"}
        )
    return out


def normalize_detail(df: pd.DataFrame) -> pd.DataFrame:
    """TAB4824 -> four-category descent breakdown."""
    out = df.copy()
    if "background" in out.columns:
        code_col = "background"
    elif "UtlBakgrund" in out.columns:
        code_col = "UtlBakgrund"
    else:
        code_col = None

    if code_col:
        out["group"] = out[code_col].astype(str).map(DETAIL_MAP)
    return out


def add_aggregated_descent(df: pd.DataFrame) -> pd.DataFrame:
    """Add `foreign_descent` / `swedish_descent` rollup rows from detail categories."""
    detail = normalize_detail(df)
    keys = _rollup_keys(detail)
    detail["descent_rollup"] = detail["group"].map(
        lambda g: "foreign_descent"
        if g in FOREIGN_DESCENT_DETAIL_GROUPS
        else "swedish_descent"
    )
    rolled = detail.groupby(keys + ["descent_rollup"], as_index=False)["count"].sum()
    rolled = rolled.rename(columns={"descent_rollup": "group"})
    return pd.concat([detail, rolled], ignore_index=True)


def _rollup_keys(df: pd.DataFrame) -> list[str]:
    """Demographic keys used when aggregating descent categories."""
    keys = [c for c in ("region", "age", "sex", "year", "series", "scenario") if c in df.columns]
    return [c for c in keys if df[c].notna().any()]


def rollup_detail_to_descent(df: pd.DataFrame) -> pd.DataFrame:
    """
    Roll TAB4824 detail categories into foreign_descent / swedish_descent.

    Foreign descent = born abroad + born in Sweden to foreign-born parent(s).
    This is the CBS-style metric that includes 2nd-generation children.
    """
    detail = normalize_detail(df)
    keys = _rollup_keys(detail)
    detail["group"] = detail["group"].map(
        lambda g: "foreign_descent"
        if g in FOREIGN_DESCENT_DETAIL_GROUPS
        else "swedish_descent"
    )
    return detail.groupby(keys + ["group"], as_index=False, dropna=False)["count"].sum()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop SCB label columns and keep standard schema."""
    drop = [c for c in df.columns if c.endswith("_label") or c in ("background", "UtlBakgrund", "metric")]
    out = df.drop(columns=[c for c in drop if c in df.columns], errors="ignore")
    present = [c for c in STANDARD_COLUMNS if c in out.columns]
    extra = [c for c in out.columns if c not in present]
    return out[present + extra]


def build_combined(
    actual: pd.DataFrame,
    projected: pd.DataFrame,
    *,
    end_year: int = DEFAULT_END_YEAR,
    scenario: str = "steady",
    metric: str = "foreign_descent",
) -> pd.DataFrame:
    combined = combine_actual_and_projected(actual, projected, end_year=end_year)
    combined["scenario"] = scenario
    combined["metric"] = metric
    return clean_dataframe(combined)