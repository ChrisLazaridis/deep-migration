"""Path-confined immutable Plan-3 comparison artifacts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from Scientific_Protocol.artifacts import ArtifactError

from .contracts import FINAL_SEEDS, KNOCKOUT_TOWERS, PARENT_FUSION_CONDITIONS


_LEGACY_MARKERS = (
    "Weights/Towers",
    "Weights/Fusion",
    "best_params",
    "Grid_Search",
    "Ablations_bak",
    "Fusion_bak",
)


def safe_component(value: str, *, label: str) -> str:
    raw = str(value)
    if (
        not raw
        or raw in {".", ".."}
        or Path(raw).name != raw
        or ".." in raw
        or any(marker in raw for marker in _LEGACY_MARKERS)
    ):
        raise ArtifactError(f"{label} must be one safe non-legacy path component.")
    return raw


def safe_relative(value: str | Path, *, label: str) -> PurePosixPath:
    raw = str(value).replace("\\", "/")
    path = PurePosixPath(raw)
    if not raw or raw == "." or path.is_absolute() or ".." in path.parts:
        raise ArtifactError(f"{label} must be a safe relative path.")
    if any(marker in raw for marker in _LEGACY_MARKERS):
        raise ArtifactError(f"{label} points to an untrusted legacy path.")
    return path


def owned_path(root: Path, relative: str | Path, *, label: str) -> Path:
    rel = safe_relative(relative, label=label)
    result = (root / Path(*rel.parts)).resolve()
    try:
        result.relative_to(root.resolve())
    except ValueError as exc:
        raise ArtifactError(f"{label} escapes its owned root.") from exc
    return result


@dataclass(frozen=True)
class ComparisonRunLayout:
    """Two explicit run roots. Construction performs no filesystem mutation."""

    weights_root: Path
    results_root: Path
    comparison_run_id: str

    def __post_init__(self) -> None:
        if not Path(self.weights_root).is_absolute():
            raise ArtifactError("Plan-3 weights_root must be absolute.")
        if not Path(self.results_root).is_absolute():
            raise ArtifactError("Plan-3 results_root must be absolute.")
        safe_component(self.comparison_run_id, label="comparison_run_id")

    @classmethod
    def from_roots(
        cls,
        *,
        weights_root: Path | str,
        results_root: Path | str,
        comparison_run_id: str,
    ) -> "ComparisonRunLayout":
        return cls(
            Path(weights_root).expanduser().resolve(),
            Path(results_root).expanduser().resolve(),
            str(comparison_run_id),
        )

    def owned_weight(self, relative: str | Path) -> Path:
        return owned_path(self.weights_root, relative, label="Plan-3 model path")

    def owned_result(self, relative: str | Path) -> Path:
        return owned_path(self.results_root, relative, label="Plan-3 result path")

    @property
    def run_manifest(self) -> Path:
        return self.results_root / "COMPARISON_RUN_MANIFEST.json"

    @property
    def feature_manifest(self) -> Path:
        return self.results_root / "manifests" / "comparison_feature_bundle.json"

    @property
    def knockout_run_manifest(self) -> Path:
        return self.results_root / "KNOCKOUT_RUN_MANIFEST.json"

    @property
    def stage_registry(self) -> Path:
        return self.results_root / "registry" / "comparison_training_registry.json"

    @property
    def stage_completion(self) -> Path:
        return self.results_root / "registry" / "COMPARISON_TRAINING_COMPLETED.json"

    @property
    def final_registry(self) -> Path:
        return self.results_root / "registry" / "comparison_model_registry.json"

    @property
    def final_completion(self) -> Path:
        return self.results_root / "registry" / "COMPLETED.json"

    def comparison_checkpoint(self, family: str, seed: int | None) -> Path:
        if family == "gm_large":
            if seed is not None:
                raise ArtifactError("GM-Large is deterministic and has no seed.")
            return self.weights_root / "models" / family / "deterministic" / "model.joblib"
        if int(seed) not in FINAL_SEEDS:
            raise ArtifactError("Comparison checkpoint uses a non-final seed.")
        suffix = "joblib" if family == "random_forest" else "pt"
        return self.weights_root / "models" / family / str(int(seed)) / f"model.{suffix}"

    def comparison_manifest(self, family: str, seed: int | None) -> Path:
        identity = "deterministic" if seed is None else str(int(seed))
        return self.results_root / "manifests" / "models" / family / f"{identity}.json"

    def comparison_log(self, family: str, seed: int | None) -> Path:
        identity = "deterministic" if seed is None else str(int(seed))
        return self.results_root / "training_logs" / "models" / family / f"{identity}.json"

    def _validate_knockout(self, parent: str, tower: str, seed: int) -> None:
        if parent not in PARENT_FUSION_CONDITIONS:
            raise ArtifactError("Unknown knockout parent condition.")
        if tower not in KNOCKOUT_TOWERS:
            raise ArtifactError("Unknown representation knockout tower.")
        if int(seed) not in FINAL_SEEDS:
            raise ArtifactError("Knockout path uses a non-final seed.")

    def knockout_checkpoint(self, parent: str, tower: str, seed: int) -> Path:
        self._validate_knockout(parent, tower, seed)
        return (
            self.weights_root
            / "ablations"
            / parent
            / f"knockout_{tower}"
            / str(int(seed))
            / "model.pt"
        )

    def knockout_manifest(self, parent: str, tower: str, seed: int) -> Path:
        self._validate_knockout(parent, tower, seed)
        return (
            self.results_root
            / "manifests"
            / "ablations"
            / parent
            / f"knockout_{tower}"
            / f"{int(seed)}.json"
        )

    def knockout_log(self, parent: str, tower: str, seed: int) -> Path:
        self._validate_knockout(parent, tower, seed)
        return (
            self.results_root
            / "training_logs"
            / "ablations"
            / parent
            / f"knockout_{tower}"
            / f"{int(seed)}.json"
        )
