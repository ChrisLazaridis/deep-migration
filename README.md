# Deep Migration

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9?logo=uv&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-EE4C2C?logo=pytorch&logoColor=white)
![Version](https://img.shields.io/badge/version-1.0.0-4C1)
![License](https://img.shields.io/badge/license-MIT-green)
![Thesis](https://img.shields.io/badge/Undergraduate%20Thesis-2025--2026-2F5D8C)

**Deep Migration** is the research codebase developed for an undergraduate thesis on **migration forecasting** using temporal graph learning, structured covariates, classical machine-learning baselines, and model fusion.

## Thesis

- **Author:** Christos Lazaridis
- **Institution:** University of Piraeus
- **Academic year:** 2025–2026
- **Supervisor:** Dr. Dionisios Sotiropoulos
- **Topic:** Temporal forecasting of migration-related inflows using graph-based and machine-learning models

The primary target is the annual **OECD B.1 inflow of foreign population by nationality into a reporting destination**. In the graph representation, edges are oriented as:

```text
CITIZENSHIP -> REF_AREA
```

This should not be interpreted as a conventional previous-residence origin–destination migration-flow matrix.

## Data

The project combines OECD migration data with demographic, economic, geographic, policy, conflict, and cultural covariates.

Main sources include:

- **OECD B.1** annual inflows of foreign population by nationality
- **OECD stock data**
- **World Bank / WDI**
- **Penn World Table (PWT)**
- **UCDP** conflict data
- **CEPII** geographic and historical relationship variables
- **DEMIG** migration-policy data
- **Passport Index** policy / mobility information
- **World Religion Database / WRP-derived data**

Raw data and frozen experiment data artifacts are **not distributed through this Git repository**. Their sources, expected layout, derived artifacts, and relevant assumptions are documented in [`DATA.md`](DATA.md).

## Results

Publication-facing derived results are included under:

```text
Results/oecd_temporal_migration/reporting/
```

This directory contains summary tables, model-comparison tables, per-year metrics, paired-comparison outputs, and generated plots.

Three high-volume corridor-level diagnostic tables are intentionally **not versioned in Git** because of their size:

```text
scientific_corridor_metrics.csv
scientific_bilateral_diagnostics.csv
scientific_bilateral_sets.csv
```

These are derived reporting artifacts rather than required model inputs or primary summary results. The remaining reporting outputs contain the compact metrics and plots used for inspection and publication-facing analysis.

## Requirements

- Python **3.10 or 3.11**
- [`uv`](https://docs.astral.sh/uv/)
- PyTorch **2.1.0**
- Dependencies declared in [`pyproject.toml`](pyproject.toml)
- Exact resolved environment stored in [`uv.lock`](uv.lock)

The canonical project Python version is recorded in [`.python-version`](.python-version).

## Setup

```bash
uv python install 3.10
uv sync --locked --extra test
```

Run the portable test suite:

```bash
uv run pytest -q
```

Data-dependent validation and full experiment execution additionally require the datasets/artifacts described in [`DATA.md`](DATA.md).

See the [experiment runner guide](Run_Management/OECD_Temporal_Migration/README.md) for the comparison HPO, optional neural HPO, rolling training, evaluation, and DGX CUDA check.

## Repository Structure

```text
Code/                  Models, training, HPO, evaluation, and data tooling
Run_Management/        Experiment orchestration used for the thesis runs
Results/
  oecd_temporal_migration/
    reporting/          Public tables, plots, and derived final reports
```

The following local paths are expected by data-dependent workflows but are intentionally not versioned:

```text
Data/
Code/Graph_data/
Code/Gravity/csvs/
```

## Documentation

- [`METHODOLOGY.md`](METHODOLOGY.md) — forecasting protocol, models, evaluation, and experimental design
- [`DATA.md`](DATA.md) — datasets, expected layout, provenance, and data-specific assumptions
- [`RUNBOOK.md`](RUNBOOK.md) — environment setup and experiment commands

## License

The source code in this repository is released under the [MIT License](LICENSE).

External datasets, reconstructed datasets, and third-party resources referenced by this project are **not relicensed by this repository** and remain subject to their respective providers' terms and licenses.
