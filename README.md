# Sweden population replacement analysis

Reproducible analysis of population composition in Sweden using [Statistics Sweden (SCB)](https://www.scb.se/) open data. Profiles **foreign descent** (including children born in Sweden to immigrant parents) vs **foreign-born only**, projects forward to 2070/2080, and produces Pallesen-style decomposition charts.

Inspired by demographic replacement work (e.g. [Jonatan Pallesen](https://x.com/jonatanpallesen) / CBS Netherlands).

**This repo is meant to be scrutinized.** Every step is a script; fetched tables are saved to CSV; assumptions live in `scenarios.json` and `project_custom.py`.

---

## Critical methodological choice: foreign descent, not foreign-born

The most important decision in this analysis is **how children of immigrants are classified**.

| Definition | SCB table | Who counts as "non-Swedish"? | Ages 0–14 share (2024) |
|------------|-----------|-------------------------------|------------------------|
| **Foreign-born** | TAB4823 | Only people born abroad | **~8%** |
| **Foreign descent (rough)** | TAB4825 | Born abroad **or** born in Sweden with ≥1 foreign-born parent | **~27%** |
| **Foreign descent (detail rollup)** | TAB4824 | Born abroad, or born in Sweden with two foreign-born parents, or one Swedish + one foreign-born parent | **~40%** |

**Children born in Sweden to immigrant parents are Swedish citizens and Swedish-born in TAB4823.** They appear as `born_in_sweden`, so any chart based only on country of birth will show ~0–8% "foreign" at young ages — even under high-migration scenarios through 2070. That is not a bug in the projection; it is the wrong metric for studying **population replacement by origin**.

This project therefore uses **TAB4824 detail rollup** as the **primary metric** (`foreign_descent`):

- `foreign_born` — born abroad  
- `born_sweden_two_foreign_parents` — 2nd generation, two immigrant parents  
- `born_sweden_mixed_parents` — 2nd generation, one immigrant parent  
- → rolled up to **`foreign_descent`** vs **`swedish_descent`**

Implementation: `foreign_descent.py` → `rollup_detail_to_descent()`. Default plots use `--metric descent`.

**Scrutiny checklist:** Compare `python sweden-pop-plot --metric birth` (misleading for young ages) against `--metric descent` (replacement-relevant). The ~5× gap at ages 0–14 is the whole point.

---

## Install (uv)

Requires [uv](https://docs.astral.sh/uv/) and network access (SCB API).

```bash
git clone <this-repo>
cd sweden-population-replacement   # or your checkout path

uv sync                            # creates .venv, installs deps + CLI entry points
```

Alternative (pip):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                   # optional: CLI commands below
```

### CLI commands (after `uv sync`)

| Command | Script equivalent |
|---------|-------------------|
| `uv run sweden-pop-fetch` | `fetch_scb_population.py` |
| `uv run sweden-pop-project --scenario steady` | `project_custom.py` |
| `uv run sweden-pop-build-descent --scenario steady` | `build_foreign_descent.py` |
| `uv run sweden-pop-plot --projection steady` | `plot_population_replacement.py` |
| `uv run sweden-pop-decompose --scenario steady` | `plot_demographic_decomposition.py` |
| `uv run sweden-pop-analyze` | `analyze_population_replacement.py` |

All commands accept the same flags as the underlying scripts (`--help` on each).

---

## Full reproduction pipeline

Run from the repository root. Generated files go to `data/` and `output/` (gitignored; reproduce locally).

```bash
# 1. Download SCB actuals (2000–2024) + official foreign-born projection (2025–2070)
uv run sweden-pop-fetch

# 2. Project foreign DESCENT forward (SCB has no official background projection to 2070)
uv run sweden-pop-project --scenario steady

# 3. Primary charts — foreign descent by age (NOT foreign-born only)
uv run sweden-pop-plot --metric descent --projection steady

# 4. Pallesen-style stacked decomposition (ages 0–64, cumulative % change)
uv run sweden-pop-decompose --scenario steady

# 5. Summary markdown + all plots
uv run sweden-pop-analyze
```

One-liner:

```bash
uv run sweden-pop-fetch && \
uv run sweden-pop-project --scenario steady && \
uv run sweden-pop-plot --metric descent --projection steady && \
uv run sweden-pop-decompose --scenario steady
```

### Verify headline numbers (steady scenario)

After step 2–3, spot-check in Python or the CSVs:

| Check | Expected (~) | File / flag |
|-------|----------------|-------------|
| Young foreign-**born** (0–14, 2070) | ~10% | `--metric birth` |
| Young foreign-**descent** (0–14, 2024) | ~40% | `foreign_descent_detail_rollup_actual.csv` |
| Young foreign-**descent** (0–14, 2070) | ~89% | `foreign_descent_detail_rollup_combined_steady.csv` |

If 2070 young descent is near zero, you are almost certainly plotting **foreign-born** instead of **foreign descent**.

---

## How the analysis works (step by step)

### Step 1 — Fetch (`fetch_scb_population.py`)

Pulls SCB PxWebApi v2 tables and writes raw + normalized CSVs:

| SCB table | Output | Role |
|-----------|--------|------|
| **TAB4823** | `birth_region.csv` | Born in Sweden vs foreign-born (2000–2024) |
| **TAB4824** | `foreign_descent_detail_actual.csv` | **Primary origin breakdown** (2002–2024) |
| **TAB4824 rollup** | `foreign_descent_detail_rollup_actual.csv` | `foreign_descent` / `swedish_descent` |
| **TAB4825** | `foreign_descent_actual.csv` | Rough background (comparison only) |
| **TAB6578** | `birth_region_projection.csv` | SCB official foreign-**born** projection 2025–2070 |

Stocks are point-in-time (31 December each year).

### Step 2 — Project (`project_custom.py`)

SCB publishes **no** long-run projection by background. We use a cohort-component model from the 2024 stock:

1. Age population one year; apply age-specific mortality  
2. Add births — split by **descent of fertile women** (higher fertility weight for foreign-descent groups)  
3. Add gross **immigration** by age (SCB TAB6579 profile: ~18% of immigrants aged 0–14)  
4. Subtract gross **emigration** (weighted toward foreign-descent stock)  

Outputs per scenario:

- `foreign_descent_detail_rollup_combined_<scenario>.csv` — **use this for primary charts**  
- `foreign_descent_combined_<scenario>.csv` — rough TAB4825-style  
- `birth_region_custom_<scenario>.csv` — foreign-born only (legacy comparison)

Assumptions: `scenarios.json` (defaults calibrated to 2022–2024: ~99k births, ~98k deaths, ~75k net migration).

### Step 3 — Plot age profiles (`plot_population_replacement.py`)

- Default `--metric descent` → detail rollup (includes 2nd generation)  
- `--metric birth` → foreign-born only (TAB6578 projection for future years)  
- `--metric rough` → TAB4825 rough division  
- Split-panel chart: ages 0–20 expanded scale so young cohorts are visible  

### Step 4 — Decomposition (`demographic_decomposition.py`)

Pallesen-style stacked area chart for **population aged 0–64**:

- Cumulative change since 2002 baseline, as % of baseline 0–64 population  
- Four components: net migration / natural change × foreign vs Swedish descent  
- Historical years: flows inferred from SCB stocks + national birth/death/migration totals  
- Projected years: cohort model flows  
- Y-axis auto-scales to full cumulative range (not capped at ±40%)  

### Step 5 — Analyze (`analyze_population_replacement.py`)

Writes `output/summary.md` with national and age-band tables for both foreign-born and foreign descent.

---

## Project layout

```
.
├── pyproject.toml              # uv / pip metadata + CLI entry points
├── scenarios.json              # projection scenario parameters
├── foreign_descent.py          # descent definitions + TAB4824 rollup
├── population_data.py          # merge actuals + projections
├── fetch_scb_population.py     # SCB download
├── project_custom.py           # cohort-component projection
├── plot_population_replacement.py
├── demographic_decomposition.py
├── plot_demographic_decomposition.py
├── analyze_population_replacement.py
├── build_foreign_descent.py    # fetch + project convenience
├── scb_flow_profiles.py        # TAB6579 migration age weights
├── data/                       # generated CSVs (gitignored)
└── output/                     # generated PNGs + summary.md (gitignored)
```

---

## Scenarios

```bash
uv run sweden-pop-project --list-scenarios
```

| Name | Description |
|------|-------------|
| `steady` | 2022–2024 average births, deaths, net migration |
| `high_migration` | 1.5× net migration |
| `low_migration` | 0.5× net migration |
| `zero_migration` | No net migration after 2024 |
| `youth_migration` | Same net migration, skewed to ages 20–35 |
| `declining_births` | Births −0.5%/year |

```bash
uv run sweden-pop-plot --projection high_migration --output-dir output/high_migration
```

Edit `scenarios.json` to add or tune assumptions. Override on CLI: `--annual-net-migration`, `--migration-multiplier`, etc.

---

## Limitations (read before critiquing)

1. **Foreign-descent projections are custom**, not SCB official. Only foreign-**born** counts have an SCB projection (TAB6578).  
2. **Historical decomposition flows** are estimated from stocks, not SCB register-level migration-by-background tables.  
3. **Detail vs rough TAB4825** disagree at young ages (~40% vs ~27% in 2024); we use detail rollup as primary.  
4. **Model simplicity**: single national mortality surface, fixed annual migration totals (scaled by scenario), fertility multipliers — not a full SCB demographic model.  
5. **Table IDs** may change when SCB publishes new vintages; re-fetch may need config updates in `fetch_scb_population.py`.

---

## Data API

- [PxWebApi v2](https://www.scb.se/en/services/open-data-api/pxwebapi/pxwebapi-2.0/)  
- Re-run `uv run sweden-pop-fetch` after SCB updates actuals or projection vintages.

## License

MIT — see [LICENSE](LICENSE).