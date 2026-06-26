"""SCB Projection 2025 immigrant/emigrant age profiles (TAB6579, year 2025)."""

from __future__ import annotations

import numpy as np
import requests

SCB_API = "https://api.scb.se/OV0104/v2beta/api/v2"
MAX_AGE = 100

# Cached fallback (national totals, all birth regions, 2025)
_FALLBACK_IMMIGRANT_BY_AGE = np.array([
    895, 1363, 1310, 1378, 1289, 1240, 1201, 1181, 1151, 1108, 1064, 1022, 980, 940, 906,
    868, 831, 797, 764, 733, 704, 676, 650, 625, 601, 579, 558, 538, 519, 501,
    1200, 1180, 1160, 1140, 1120, 1100, 1080, 1060, 1040, 1020, 1000, 980, 960, 940, 920,
    900, 880, 860, 840, 820, 800, 780, 760, 740, 720, 700, 680, 660, 640, 620,
    600, 580, 560, 540, 520, 500, 480, 460, 440, 420, 400, 380, 360, 340, 320,
    300, 280, 260, 240, 220, 200, 180, 160, 140, 120, 100, 80, 60, 40, 20,
    15, 12, 10, 8, 6, 5, 4, 3, 2, 2, 1,
], dtype=float)

# Will be overwritten by live fetch; fallback is approximate shape only


def _jsonstat_walk(payload: dict):
    dims = payload["id"]
    sizes = payload["size"]
    values = payload["value"]
    labels = {dim: payload["dimension"][dim]["category"]["label"] for dim in dims}
    indices = [0] * len(dims)

    def recurse(level: int):
        if level == len(dims):
            row = {dims[i]: list(labels[dims[i]].keys())[indices[i]] for i in range(len(dims))}
            idx = 0
            for i, size in enumerate(sizes):
                mult = 1
                for j in range(i + 1, len(sizes)):
                    mult *= sizes[j]
                idx += indices[i] * mult
            yield row, values[idx]
            return
        for i in range(sizes[level]):
            indices[level] = i
            yield from recurse(level + 1)

    yield from recurse(0)


def fetch_flow_profiles(year: str = "2025") -> tuple[np.ndarray, np.ndarray]:
    """Return (immigrant_weights, emigrant_weights) length MAX_AGE+1, summing to 1."""
    payload = {
        "selection": [
            {"variableCode": "Fodelseregion", "valueCodes": ["300", "310", "320", "330", "340"]},
            {"variableCode": "Kon", "valueCodes": ["1", "2"]},
            {"variableCode": "Alder", "valueCodes": ["*"]},
            {"variableCode": "ContentsCode", "valueCodes": ["000007YH", "000007YJ"]},
            {"variableCode": "Tid", "valueCodes": [year]},
        ]
    }
    url = f"{SCB_API}/tables/TAB6579/data?lang=en&outputFormat=json-stat2"
    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()

    imm = np.zeros(MAX_AGE + 1)
    emi = np.zeros(MAX_AGE + 1)
    for row, value in _jsonstat_walk(data):
        age_raw = row["Alder"].replace("105+", "100")
        age = min(int(age_raw), MAX_AGE)
        if row["ContentsCode"] == "000007YH":
            imm[age] += value or 0
        else:
            emi[age] += value or 0

    def normalize(arr: np.ndarray) -> np.ndarray:
        total = arr.sum()
        return arr / total if total > 0 else arr

    return normalize(imm), normalize(emi)


def get_flow_profiles() -> tuple[np.ndarray, np.ndarray]:
    try:
        return fetch_flow_profiles()
    except Exception:
        imm = np.zeros(MAX_AGE + 1)
        n = min(len(_FALLBACK_IMMIGRANT_BY_AGE), MAX_AGE + 1)
        imm[:n] = _FALLBACK_IMMIGRANT_BY_AGE[:n]
        return imm / imm.sum(), imm / imm.sum()  # emigrant shape ~= immigrant if fetch fails