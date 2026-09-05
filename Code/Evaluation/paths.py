"""Path-confined immutable Plan-3 evaluation outputs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from Scientific_Protocol.artifacts import ArtifactError


def _component(value: str, *, label: str) -> str:
    raw = str(value)
    if not raw or raw in {".", ".."} or Path(raw).name != raw or ".." in raw:
        raise ArtifactError(f"{label} must be one safe path component.")
    return raw


def _owned(root: Path, relative: str | Path, *, label: str) -> Path:
    path = Path(str(relative))
    if path.is_absolute() or ".." in path.parts:
        raise ArtifactError(f"{label} must be a safe relative path.")
    result = (root / path).resolve()
    try:
        result.relative_to(root.resolve())
    except ValueError as exc:
        raise ArtifactError(f"{label} escapes its owned root.") from exc
    return result


@dataclass(frozen=True)
class EvaluationRunLayout:
    results_root: Path
    evaluation_run_id: str

    def __post_init__(self) -> None:
        if not Path(self.results_root).is_absolute():
            raise ArtifactError("Evaluation results_root must be absolute.")
        _component(self.evaluation_run_id, label="evaluation_run_id")

    @classmethod
    def from_root(
        cls, *, results_root: Path | str, evaluation_run_id: str
    ) -> "EvaluationRunLayout":
        return cls(
            Path(results_root).expanduser().resolve(), str(evaluation_run_id)
        )

    def owned_result(self, relative: str | Path) -> Path:
        return _owned(self.results_root, relative, label="evaluation artifact")

    @property
    def run_manifest(self) -> Path:
        return self.results_root / "EVALUATION_RUN_MANIFEST.json"

    @property
    def test_open_authorization(self) -> Path:
        return self.results_root / "TEST_OPEN_AUTHORIZATION.json"

    @property
    def deterministic_baseline_spec(self) -> Path:
        return self.results_root / "DETERMINISTIC_BASELINE_SPEC.json"

    @property
    def evaluation_roster(self) -> Path:
        return self.results_root / "EVALUATION_MODEL_ROSTER.json"

    @property
    def outer_test_identity(self) -> Path:
        return self.results_root / "OUTER_TEST_IDENTITY.json"

    def unit_root(self, model_slug: str) -> Path:
        _component(model_slug, label="model_slug")
        return self.results_root / "model_units" / model_slug

    def raw_year_ledger(self, model_slug: str, year: int) -> Path:
        return self.unit_root(model_slug) / str(int(year)) / "prediction_ledger.parquet"

    def scored_year_ledger(self, model_slug: str, year: int) -> Path:
        return self.unit_root(model_slug) / str(int(year)) / "scored_ledger.parquet"

    def state_snapshot(self, model_slug: str, year: int) -> Path:
        return self.unit_root(model_slug) / str(int(year)) / "state.joblib"

    def year_completion(self, model_slug: str, year: int) -> Path:
        return self.unit_root(model_slug) / str(int(year)) / "COMPLETED.json"

    def numerical_divergence(self, model_slug: str, year: int) -> Path:
        return self.unit_root(model_slug) / str(int(year)) / "NUMERICAL_DIVERGENCE.json"

    def trajectory_terminal(self, model_slug: str) -> Path:
        return self.unit_root(model_slug) / "TRAJECTORY_TERMINAL.json"

    def raw_ledger(self, model_slug: str) -> Path:
        return self.results_root / "prediction_ledgers" / model_slug / "prediction_ledger.parquet"

    def scored_ledger(self, model_slug: str) -> Path:
        return self.results_root / "scored_ledgers" / model_slug / "scored_ledger.parquet"

    def protocol_audit(self, model_slug: str) -> Path:
        return self.results_root / "prediction_ledgers" / model_slug / "prediction_protocol_audit.csv"

    @property
    def per_seed_metrics(self) -> Path:
        return self.results_root / "metrics" / "per_seed_metrics.parquet"

    @property
    def per_seed_world_metrics(self) -> Path:
        return self.results_root / "metrics" / "per_seed_world_metrics.parquet"

    @property
    def per_seed_comparable_metrics(self) -> Path:
        return self.results_root / "metrics" / "per_seed_comparable_mass_metrics.parquet"

    @property
    def comparable_diagnostics(self) -> Path:
        return self.results_root / "comparable_mass" / "destination_year.parquet"

    @property
    def destination_total_diagnostics(self) -> Path:
        return self.results_root / "metrics" / "destination_total_diagnostics.parquet"

    @property
    def condition_coverage(self) -> Path:
        return self.results_root / "metrics" / "condition_coverage.parquet"

    @property
    def seed_summary(self) -> Path:
        return self.results_root / "metrics" / "aggregated" / "model_seed_summary.parquet"

    @property
    def paired_differences(self) -> Path:
        return self.results_root / "statistical_comparisons" / "paired_seed_differences.parquet"

    @property
    def paired_bootstrap(self) -> Path:
        return self.results_root / "statistical_comparisons" / "paired_corridor_bootstrap.parquet"

    @property
    def unpaired_comparisons(self) -> Path:
        return self.results_root / "statistical_comparisons" / "unpaired_between_family.parquet"

    @property
    def ensemble_ledgers(self) -> Path:
        return self.results_root / "ensembles" / "optional_prediction_ensembles.parquet"

    @property
    def tables_root(self) -> Path:
        return self.results_root / "tables"

    @property
    def plots_root(self) -> Path:
        return self.results_root / "plots"

    @property
    def final_audit(self) -> Path:
        return self.results_root / "FINAL_COMPLETION_AUDIT.json"

    @property
    def final_registry(self) -> Path:
        return self.results_root / "registry" / "final_evaluation_registry.json"

    @property
    def final_completion(self) -> Path:
        return self.results_root / "registry" / "COMPLETED.json"

    @property
    def model_unit_index(self) -> Path:
        return self.results_root / "MODEL_UNIT_INDEX.json"

    @property
    def evaluation_code_dependency_manifest(self) -> Path:
        return self.results_root / "EVALUATION_CODE_DEPENDENCY_MANIFEST.json"

    @property
    def repair_authorization(self) -> Path:
        return self.results_root / "EVALUATION_REPAIR_AUTHORIZATION.json"
