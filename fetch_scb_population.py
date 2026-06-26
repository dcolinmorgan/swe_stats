#!/usr/bin/env python3
"""Fetch Swedish population composition data from SCB (Statistics Sweden) PxWebApi v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import requests

from foreign_descent import clean_dataframe, normalize_detail, normalize_rough, rollup_detail_to_descent
from population_data import DEFAULT_END_YEAR, PROJECTION_START_YEAR, combine_actual_and_projected

SCB_API = "https://api.scb.se/OV0104/v2beta/api/v2"
DATA_DIR = Path(__file__).parent / "data"
PROJECTION_END_YEAR = DEFAULT_END_YEAR

TABLES = {
    # Born in Sweden vs foreign-born by single-year age (2000–2024)
    "birth_region": {
        "id": "TAB4823",
        "label": "Born in Sweden vs foreign-born",
        "selection": [
            {"variableCode": "Region", "valueCodes": ["00"]},
            {"variableCode": "Alder", "valueCodes": ["*"]},
            {"variableCode": "Kon", "valueCodes": ["1", "2"]},
            {"variableCode": "Fodelseregion", "valueCodes": ["09", "11"]},
            {"variableCode": "ContentsCode", "valueCodes": ["000001NS"]},
            {"variableCode": "Tid", "valueCodes": ["*"]},
        ],
        "rename": {
            "Region": "region",
            "Alder": "age",
            "Kon": "sex",
            "Fodelseregion": "birth_region",
            "ContentsCode": "metric",
            "Tid": "year",
        },
        "birth_region_map": {"09": "born_in_sweden", "11": "foreign_born"},
    },
    # Foreign descent (rough): born abroad OR born in Sweden to ≥1 foreign-born parent (2002–2024)
    "foreign_descent": {
        "id": "TAB4825",
        "label": "Foreign descent (rough division)",
        "selection": [
            {"variableCode": "Region", "valueCodes": ["00"]},
            {"variableCode": "UtlBakgrund", "valueCodes": ["1", "2"]},
            {"variableCode": "Alder", "valueCodes": ["*"]},
            {"variableCode": "Kon", "valueCodes": ["1", "2"]},
            {"variableCode": "ContentsCode", "valueCodes": ["000001NU"]},
            {"variableCode": "Tid", "valueCodes": ["*"]},
        ],
        "rename": {
            "Region": "region",
            "UtlBakgrund": "background",
            "Alder": "age",
            "Kon": "sex",
            "ContentsCode": "metric",
            "Tid": "year",
        },
        "background_map": {"1": "foreign_descent", "2": "swedish_descent"},
    },
    # Foreign descent (detailed): CBS-style origin categories (2002–2024)
    "foreign_descent_detail": {
        "id": "TAB4824",
        "label": "Foreign descent (detailed division)",
        "selection": [
            {"variableCode": "Region", "valueCodes": ["00"]},
            {"variableCode": "UtlBakgrund", "valueCodes": ["08", "4", "5", "6"]},
            {"variableCode": "Alder", "valueCodes": ["*"]},
            {"variableCode": "Kon", "valueCodes": ["1", "2"]},
            {"variableCode": "ContentsCode", "valueCodes": ["000001NT"]},
            {"variableCode": "Tid", "valueCodes": ["*"]},
        ],
        "rename": {
            "Region": "region",
            "UtlBakgrund": "background",
            "Alder": "age",
            "Kon": "sex",
            "ContentsCode": "metric",
            "Tid": "year",
        },
        "detail_map": {
            "08": "foreign_born",
            "4": "born_sweden_two_foreign_parents",
            "5": "born_sweden_mixed_parents",
            "6": "swedish_descent",
        },
    },
    # Legacy alias kept for compatibility
    "background": {
        "id": "TAB4825",
        "label": "Swedish vs foreign background (legacy name)",
        "selection": [
            {"variableCode": "Region", "valueCodes": ["00"]},
            {"variableCode": "UtlBakgrund", "valueCodes": ["1", "2"]},
            {"variableCode": "Alder", "valueCodes": ["*"]},
            {"variableCode": "Kon", "valueCodes": ["1", "2"]},
            {"variableCode": "ContentsCode", "valueCodes": ["000001NU"]},
            {"variableCode": "Tid", "valueCodes": ["*"]},
        ],
        "rename": {
            "Region": "region",
            "UtlBakgrund": "background",
            "Alder": "age",
            "Kon": "sex",
            "ContentsCode": "metric",
            "Tid": "year",
        },
        "background_map": {"1": "foreign_background", "2": "swedish_background"},
    },
    # SCB Projection 2025: born in Sweden / foreign-born by age (2025–2120)
    "birth_region_projection": {
        "id": "TAB6578",
        "label": "Projection 2025 — born in Sweden vs foreign-born",
        "selection": [
            {"variableCode": "InrikesUtrikes", "valueCodes": ["13", "23"]},
            {"variableCode": "Alder", "valueCodes": ["*"]},
            {"variableCode": "Kon", "valueCodes": ["1", "2"]},
            {"variableCode": "ContentsCode", "valueCodes": ["000007YE"]},
            {"variableCode": "Tid", "valueCodes": ["range(2025,2071)"]},
        ],
        "rename": {
            "InrikesUtrikes": "birth_region",
            "Alder": "age",
            "Kon": "sex",
            "ContentsCode": "metric",
            "Tid": "year",
        },
        "birth_region_map": {"13": "born_in_sweden", "23": "foreign_born"},
        "region": "00",
    },
}


def _metadata(table_id: str) -> dict[str, Any]:
    url = f"{SCB_API}/tables/{table_id}/metadata?lang=en"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.json()


def _all_codes(meta: dict[str, Any], variable: str) -> list[str]:
    return list(meta["dimension"][variable]["category"]["index"].keys())


def _resolve_year_codes(meta: dict[str, Any], variable: str, spec: str) -> list[str]:
    all_years = _all_codes(meta, variable)
    if spec.startswith("range(") and spec.endswith(")"):
        start, end = spec[6:-1].split(",")
        start_year, end_year = int(start.strip()), int(end.strip())
        return [y for y in all_years if start_year <= int(y) <= end_year]
    return all_years


def _fetch_table(config: dict[str, Any]) -> dict[str, Any]:
    meta = _metadata(config["id"])
    selection = []
    for item in config["selection"]:
        codes = item["valueCodes"]
        if codes == ["*"]:
            codes = _all_codes(meta, item["variableCode"])
        elif len(codes) == 1 and codes[0].startswith("range("):
            codes = _resolve_year_codes(meta, item["variableCode"], codes[0])
        selection.append({"variableCode": item["variableCode"], "valueCodes": codes})

    url = f"{SCB_API}/tables/{config['id']}/data?lang=en&outputFormat=json-stat2"
    response = requests.post(url, json={"selection": selection}, timeout=120)
    response.raise_for_status()
    return response.json()


def _jsonstat_to_df(payload: dict[str, Any], config: dict[str, Any]) -> pd.DataFrame:
    dims = payload["id"]
    sizes = payload["size"]
    labels = {dim: payload["dimension"][dim]["category"]["label"] for dim in dims}
    values = payload["value"]

    rows = []
    indices = [0] * len(dims)

    def recurse(level: int) -> None:
        if level == len(dims):
            row = {}
            for i, dim in enumerate(dims):
                code = list(labels[dim].keys())[indices[i]]
                row[dim] = code
                row[f"{dim}_label"] = labels[dim][code]
            idx = 0
            for i, size in enumerate(sizes):
                multiplier = 1
                for j in range(i + 1, len(sizes)):
                    multiplier *= sizes[j]
                idx += indices[i] * multiplier
            row["count"] = values[idx]
            rows.append(row)
            return

        for i in range(sizes[level]):
            indices[level] = i
            recurse(level + 1)

    recurse(0)
    df = pd.DataFrame(rows)
    df = df.rename(columns=config["rename"])

    if "birth_region" in df.columns:
        df["group"] = df["birth_region"].map(config["birth_region_map"])
    if "background" in df.columns:
        mapping = config.get("detail_map") or config.get("background_map", {})
        df["group"] = df["background"].map(mapping)

    df["sex"] = df["sex"].map({"1": "men", "2": "women"})
    df["age"] = df["age"].replace({"100+": 100, "105+": 100}).astype(int)
    df["year"] = df["year"].astype(int)
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(int)
    if "region" in config:
        df["region"] = config["region"]
    return df


def fetch_all(save: bool = True) -> dict[str, pd.DataFrame]:
    DATA_DIR.mkdir(exist_ok=True)
    results: dict[str, pd.DataFrame] = {}

    for name, config in TABLES.items():
        print(f"Fetching {config['label']} ({config['id']})...")
        payload = _fetch_table(config)
        df = _jsonstat_to_df(payload, config)
        results[name] = df
        if save:
            path = DATA_DIR / f"{name}.csv"
            df.to_csv(path, index=False)
            print(f"  Saved {len(df):,} rows -> {path}")

    if "birth_region" in results and "birth_region_projection" in results:
        combined = combine_actual_and_projected(
            results["birth_region"],
            results["birth_region_projection"],
            projected_from=PROJECTION_START_YEAR,
            end_year=PROJECTION_END_YEAR,
        )
        results["birth_region_combined"] = combined
        if save:
            path = DATA_DIR / "birth_region_combined.csv"
            combined.to_csv(path, index=False)
            print(
                f"  Saved combined actual+projected ({PROJECTION_START_YEAR}-{PROJECTION_END_YEAR}) "
                f"-> {path}"
            )

    if "foreign_descent" in results and save:
        fd = clean_dataframe(normalize_rough(results["foreign_descent"]))
        fd["metric"] = "foreign_descent_rough"
        fd.to_csv(DATA_DIR / "foreign_descent_actual.csv", index=False)
        print(f"  Saved foreign descent actuals -> {DATA_DIR / 'foreign_descent_actual.csv'}")

    if "foreign_descent_detail" in results and save:
        fdd = clean_dataframe(normalize_detail(results["foreign_descent_detail"]))
        fdd["metric"] = "foreign_descent_detail"
        fdd.to_csv(DATA_DIR / "foreign_descent_detail_actual.csv", index=False)
        print(f"  Saved foreign descent (detail) -> {DATA_DIR / 'foreign_descent_detail_actual.csv'}")

        rollup = rollup_detail_to_descent(results["foreign_descent_detail"])
        rollup = clean_dataframe(rollup)
        rollup["metric"] = "foreign_descent_detail_rollup"
        rollup.to_csv(DATA_DIR / "foreign_descent_detail_rollup_actual.csv", index=False)
        print(
            f"  Saved foreign descent rollup (CBS-style, incl. 2nd gen) -> "
            f"{DATA_DIR / 'foreign_descent_detail_rollup_actual.csv'}"
        )

    return results


def main() -> None:
    fetch_all()


if __name__ == "__main__":
    main()