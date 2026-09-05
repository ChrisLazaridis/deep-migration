"""Owned paths for the immutable Plan-2 final-run contract.

This module deliberately knows nothing about legacy ``Weights`` or ``Results``
layouts.  A final run receives two explicit roots: one for model bytes and one
for manifests/registries.  Neither root is created by validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .artifacts import ArtifactError


FINAL_ARTIFACT_VERSION = "scientific_final_v1"
FINAL_CUTOFF_YEAR = 2018
FINAL_SEEDS = (101, 202, 303, 404, 505)
FINAL_CONDITIONS = ("rolling", "rf_distill")

_LEGACY_MARKERS = (
    "Grid_Search",
    "best_params",
    "Weights/Towers",
    "Weights/Fusion",
    "Code/Weights/Towers",
    "Code/Weights/Fusion",
    "tuning_",
)


def _validate_relative(value: str | Path, *, label: str) -> PurePosixPath:
    raw = str(value).replace("\\", "/")
    path = PurePosixPath(raw)
    if path.is_absolute() or not raw or raw == ".":
        raise ArtifactError(f"{label} must be a non-empty relative path.")
    if ".." in path.parts:
        raise ArtifactError(f"{label} contains path traversal.")
    if any(marker in raw for marker in _LEGACY_MARKERS):
        raise ArtifactError(f"{label} points to an untrusted legacy path.")
    return path


def _owned(root: Path, relative: str | Path, *, label: str) -> Path:
    rel = _validate_relative(relative, label=label)
    candidate = (root / Path(*rel.parts)).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ArtifactError(f"{label} resolves outside its owned root.") from exc
    return candidate


@dataclass(frozen=True)
class FinalRunLayout:
    """Explicit, versioned model/results roots for one final run."""

    weights_root: Path
    results_root: Path
    final_run_id: str

    def __post_init__(self) -> None:
        for root_name, root in (("weights_root", self.weights_root), ("results_root", self.results_root)):
            if not Path(root).is_absolute():
                raise ArtifactError(f"{root_name} must be absolute.")
        run_id = str(self.final_run_id)
        if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ArtifactError("final_run_id must be one safe path component.")
        if ".." in run_id or any(marker in run_id for marker in _LEGACY_MARKERS):
            raise ArtifactError("final_run_id is not an owned scientific-final identifier.")

    @classmethod
    def from_roots(cls, *, weights_root: Path | str, results_root: Path | str, final_run_id: str) -> "FinalRunLayout":
        weights = Path(weights_root).expanduser().resolve()
        results = Path(results_root).expanduser().resolve()
        return cls(weights, results, str(final_run_id))

    @property
    def towers_root(self) -> Path:
        return self.weights_root / "towers"

    @property
    def fusion_root(self) -> Path:
        return self.weights_root / "fusion"

    @property
    def initialization_root(self) -> Path:
        return self.weights_root / "fusion_initialization"

    @property
    def manifests_root(self) -> Path:
        return self.results_root / "manifests"

    @property
    def registry_root(self) -> Path:
        return self.results_root / "registry"

    @property
    def logs_root(self) -> Path:
        return self.results_root / "training_logs"

    @property
    def run_manifest_path(self) -> Path:
        return self.results_root / "FINAL_RUN_MANIFEST.json"

    def owned_weights_path(self, relative: str | Path) -> Path:
        return _owned(self.weights_root, relative, label="final weight path")

    def owned_results_path(self, relative: str | Path) -> Path:
        return _owned(self.results_root, relative, label="final result path")

    def tower_checkpoint(self, seed: int, family: str) -> Path:
        if int(seed) not in FINAL_SEEDS or family not in {"tower_a", "tower_b", "tower_c"}:
            raise ArtifactError("Invalid final tower seed or family.")
        return self.towers_root / str(int(seed)) / family / "model.pt"

    def fusion_checkpoint(self, seed: int, condition: str) -> Path:
        if int(seed) not in FINAL_SEEDS or condition not in FINAL_CONDITIONS:
            raise ArtifactError("Invalid final Fusion seed or condition.")
        return self.fusion_root / condition / str(int(seed)) / "model.pt"

    def tower_manifest(self, seed: int, family: str) -> Path:
        return self.manifests_root / "towers" / str(int(seed)) / f"{family}.json"

    def fusion_manifest(self, seed: int, condition: str) -> Path:
        return self.manifests_root / "fusion" / condition / f"{int(seed)}.json"

    def tower_training_logs(self, seed: int, family: str) -> Path:
        if int(seed) not in FINAL_SEEDS or family not in {
            "tower_a", "tower_b", "tower_c",
        }:
            raise ArtifactError("Invalid final tower log seed or family.")
        return self.logs_root / family / str(int(seed))

    def fusion_training_logs(self, seed: int, condition: str) -> Path:
        if int(seed) not in FINAL_SEEDS or condition not in FINAL_CONDITIONS:
            raise ArtifactError("Invalid final Fusion log seed or condition.")
        return self.logs_root / "fusion" / condition / str(int(seed))

    def tower_bundle_manifest(self, seed: int) -> Path:
        return self.towers_root / str(int(seed)) / "tower_bundle.json"

    def initialization_manifest(self, seed: int) -> Path:
        return self.initialization_root / str(int(seed)) / "initialization.json"

    def registry_path(self) -> Path:
        return self.registry_root / "final_model_registry.json"

    def registry_completion_path(self) -> Path:
        return self.registry_root / "COMPLETED.json"
