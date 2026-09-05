# Runbook

This document contains the minimal environment and execution instructions for the undergraduate thesis project **Deep Migration**.

## Requirements

- Python **3.10 or 3.11** (`pyproject.toml` requires `>=3.10,<3.12`)
- [`uv`](https://docs.astral.sh/uv/)
- Git
- A CUDA-capable GPU is recommended for full neural-model HPO and training

The project environment is defined by:

```text
pyproject.toml
uv.lock
.python-version
```

PyTorch is pinned to **2.1.0**.

## Portable Setup

From the repository root:

```bash
uv python install 3.10
uv sync --locked --extra test
```

Run the portable test suite:

```bash
uv run pytest -q
```

A clean Git clone does **not** contain the raw/frozen data artifacts required by data-dependent validation and the complete experiment. See [`DATA.md`](DATA.md) for the expected local layout.

## Data Validation

Once the required data artifacts have been provided locally, validate them with:

```bash
uv run --project . --directory Code python -m build_data validate
```

Available data commands include:

```bash
uv run --project . --directory Code python -m build_data validate
uv run --project . --directory Code python -m build_data graph
uv run --project . --directory Code python -m build_data gravity
uv run --project . --directory Code python -m build_data all
```

`validate` is read-only.

## Experiment Workflow

The thesis experiment is organized into three stages:

```text
Hyperparameter optimization
        ↓
Rolling training and prediction
        ↓
Evaluation and finalization
```

The orchestration scripts are stored under:

```text
Run_Management/OECD_Temporal_Migration/
```

Primary commands:

```bash
./Run_Management/OECD_Temporal_Migration/scripts/run_hpo.sh validate
./Run_Management/OECD_Temporal_Migration/scripts/run_hpo.sh run

./Run_Management/OECD_Temporal_Migration/scripts/run_training.sh validate
./Run_Management/OECD_Temporal_Migration/scripts/run_training.sh run

./Run_Management/OECD_Temporal_Migration/scripts/run_evaluation.sh validate
./Run_Management/OECD_Temporal_Migration/scripts/run_evaluation.sh run
```

Resume variants are available for interrupted managed runs.

## Run Management Platform

Run Management is Bash/POSIX-oriented. On Windows, use **WSL** for the managed HPO/training/evaluation workflow.

The Python code and portable tests can be used directly from Windows through `uv`, but the orchestration layer relies on POSIX process groups, signals, and shell tooling.

### Local backend

Inside Linux/WSL, run `uv sync` in that environment and configure Run Management to use the resulting virtual environment:

```bash
uv python install 3.10
uv sync --locked --extra test

export EXECUTION_BACKEND=local
export PYTHON_BIN="$PWD/.venv/bin/python"
export TMP_ROOT="$PWD/.runtime/oecd_temporal_migration"

source ./Run_Management/OECD_Temporal_Migration/env.sh
```

The generalized Run Management defaults to local execution and configurable resource paths. Existing `CUDA_VISIBLE_DEVICES` masks are preserved.

### Singularity backend

The original production experiments used Singularity on GPU infrastructure. Singularity execution remains supported as an explicit backend:

```bash
export EXECUTION_BACKEND=singularity
export IMAGE=/path/to/torch.sif
export CONTAINER_PYTHON=/opt/conda/bin/python
export PHYSICAL_GPU=0

source ./Run_Management/OECD_Temporal_Migration/env.sh
```

Machine-specific paths and GPU assignments from the original experiment are not public runtime requirements.

## Reproduction Notes

The complete HPO and rolling experiment is computationally expensive.

For code review or local verification, the recommended minimum checks are:

```bash
uv sync --locked --extra test
uv run pytest -q
```

Once the required data bundle is present locally, also run:

```bash
uv run --project . --directory Code python -m build_data validate
```

For details on the forecasting protocol, see [`METHODOLOGY.md`](METHODOLOGY.md).

For details on the datasets and expected artifacts, see [`DATA.md`](DATA.md).

## License

The project source code is released under the [MIT License](LICENSE). External datasets are governed by their respective providers' licenses and terms.
