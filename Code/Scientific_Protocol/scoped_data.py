"""Strict year-scoped data capabilities for Plan-1 folds.

This module never calls ``GraphArtifacts.load``.  Source arrays are memory
mapped and only permitted slices are materialized.  A fold's model adapter gets
training and target-free prediction views; validation truth is a separate
scoring capability.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .artifacts import ArtifactError, sha256_array, sha256_file, sha256_json
from .constants import OUTER_TEST_YEARS, START_YEAR, DevelopmentFold

ARRAY_FILES = {
    "raw_targets": "bilateral_target_flows.npy",
    "observed_mask": "bilateral_target_observed_mask.npy",
    "inference_mask": "inference_edge_mask.npy",
    "legacy_state": "adj_matrices.npy",
    "world_totals": "world_inflow_totals.npy",
    "world_available": "world_inflow_available_mask.npy",
}
CAUSAL_MASK_DIRECTORY = "causal_masks_v1"
CAUSAL_MASK_SCHEMA_VERSION = "causal_masks_schema_v1"
CAUSAL_MASK_ARTIFACT_VERSION = "causal_masks_v1"


def _resolve_provenance_path(graph_dir: Path, raw_path: str | None) -> Path:
    """Resolve historical absolute provenance paths without rewriting manifests."""
    if not raw_path:
        return Path("")
    path = Path(raw_path)
    if path.exists():
        return path
    if not path.is_absolute():
        relative = graph_dir / path
        if relative.exists():
            return relative

    normalized = str(raw_path).replace("\\", "/")
    graph_marker = "/Code/Graph_data/"
    if graph_marker in normalized:
        relative = graph_dir / Path(normalized.split(graph_marker, 1)[1])
        if relative.exists():
            return relative

    data_marker = "/Data/"
    if data_marker in normalized:
        repository_root = next(
            (
                parent for parent in (graph_dir, *graph_dir.parents)
                if (parent / "Code").is_dir() and (parent / "Data").is_dir()
            ),
            None,
        )
        if repository_root is not None:
            relative = repository_root / "Data" / Path(normalized.split(data_marker, 1)[1])
            if relative.exists():
                return relative
    return path


class Capability(str, Enum):
    TRAINING = "training"
    PREDICTION = "prediction"
    SCORING = "scoring"


@dataclass(frozen=True)
class NodeUniverseManifest:
    """Auditable node-order provenance.

    ``from_labels`` is retained solely for tiny synthetic fixtures.  It is
    deliberately marked as such and is not accepted when a repository loads
    its production manifest.  Production manifests must be built from a real
    metadata file and carry its byte hash.
    """

    labels: tuple[str, ...]
    source_kind: str
    source_description: str
    provenance_hash: str
    source_path: str | None = None
    source_file_sha256: str | None = None
    extraction_version: str = "unknown"
    ordering_logic: str = "lexicographic_alpha3"
    duplicate_check: str = "exact_code_uniqueness"
    node_order_hash: str = ""
    max_source_year: int | None = None
    future_safe: bool | None = None
    outer_test_years_used: bool | None = None
    schema_version: str = "node_universe_v1"

    def __post_init__(self) -> None:
        if self.source_kind not in {
            "non_outcome_metadata",
            "pretest_b1_identifier_inventory",
            "synthetic_fixture",
        }:
            raise ArtifactError("Unsupported node-universe source kind.")
        if self.source_kind == "pretest_b1_identifier_inventory" and (
            self.max_source_year != 2018
            or self.future_safe is not True
            or self.outer_test_years_used is not False
        ):
            raise ArtifactError("Pretest B.1 node-universe policy is invalid.")
        if not self.labels or len(set(self.labels)) != len(self.labels):
            raise ArtifactError("Node universe labels must be non-empty and unique.")
        expected_order_hash = sha256_json(list(self.labels))
        if self.node_order_hash and self.node_order_hash != expected_order_hash:
            raise ArtifactError("Node-order hash mismatch.")
        expected = sha256_json({
            "labels": list(self.labels),
            "source_kind": self.source_kind,
            "source_description": self.source_description,
            "source_path": self.source_path,
            "source_file_sha256": self.source_file_sha256,
            "extraction_version": self.extraction_version,
            "ordering_logic": self.ordering_logic,
            "duplicate_check": self.duplicate_check,
            "node_order_hash": expected_order_hash,
        })
        if self.source_kind == "pretest_b1_identifier_inventory":
            expected = sha256_json(
                {
                    "labels": list(self.labels),
                    "source_kind": self.source_kind,
                    "source_description": self.source_description,
                    "source_path": self.source_path,
                    "source_file_sha256": self.source_file_sha256,
                    "extraction_version": self.extraction_version,
                    "ordering_logic": self.ordering_logic,
                    "duplicate_check": self.duplicate_check,
                    "node_order_hash": expected_order_hash,
                    "max_source_year": self.max_source_year,
                    "future_safe": self.future_safe,
                    "outer_test_years_used": self.outer_test_years_used,
                }
            )
        if self.provenance_hash != expected:
            raise ArtifactError("Node-universe provenance hash mismatch.")

    @classmethod
    def from_labels(cls, labels: list[str] | tuple[str, ...], source_description: str) -> "NodeUniverseManifest":
        """Create a non-production fixture manifest.

        This method must never be used to publish a real protocol run.  The
        explicit marker lets tests use small arrays without pretending that a
        hand-written list is independent provenance.
        """
        labels_tuple = tuple(str(label) for label in labels)
        order_hash = sha256_json(list(labels_tuple))
        return cls(
            labels=labels_tuple,
            source_kind="synthetic_fixture",
            source_description=source_description,
            provenance_hash=sha256_json({
                "labels": list(labels_tuple), "source_kind": "synthetic_fixture",
                "source_description": source_description, "source_path": None,
                "source_file_sha256": None, "extraction_version": "fixture",
                "ordering_logic": "caller_supplied_fixture_order",
                "duplicate_check": "exact_code_uniqueness",
                "node_order_hash": order_hash,
            }),
            extraction_version="fixture",
            ordering_logic="caller_supplied_fixture_order",
            node_order_hash=order_hash,
        )

    @classmethod
    def from_metadata_source(
        cls,
        source_path: Path | str,
        *,
        labels: list[str] | tuple[str, ...] | None = None,
        code_column: str = "Alpha-3 code",
        extraction_version: str = "iso_lookup_v1",
    ) -> "NodeUniverseManifest":
        """Build provenance from an actual non-outcome metadata CSV.

        When ``labels`` is supplied it is treated as the expected tensor order:
        every code must be present in the independent source, and the final
        order is checked rather than silently sorted.  Production callers must
        additionally compare the result with every graph tensor via
        :func:`compare_node_order_to_tensors`.
        """
        path = Path(source_path)
        if not path.exists():
            raise FileNotFoundError(path)
        source_hash = sha256_file(path)
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or code_column not in reader.fieldnames:
                raise ArtifactError(f"Metadata source lacks required code column {code_column!r}.")
            source_codes = [str(row.get(code_column, "")).strip().upper() for row in reader]
        if any(not code for code in source_codes):
            raise ArtifactError("Metadata source contains an empty node code.")
        if len(set(source_codes)) != len(source_codes):
            raise ArtifactError("Metadata source contains duplicate node codes.")
        if labels is None:
            ordered = tuple(sorted(source_codes))
            ordering = "lexicographic_alpha3_from_metadata_source"
        else:
            ordered = tuple(str(label).strip().upper() for label in labels)
            if len(set(ordered)) != len(ordered):
                raise ArtifactError("Requested node order contains duplicates.")
            missing = sorted(set(ordered) - set(source_codes))
            if missing:
                raise ArtifactError(f"Node tensor order contains codes absent from metadata: {missing[:8]}.")
            ordering = "validated_tensor_order_against_metadata_source"
        order_hash = sha256_json(list(ordered))
        payload = {
            "labels": list(ordered), "source_kind": "non_outcome_metadata",
            "source_description": f"{path.name}:{code_column}",
            "source_path": str(path.resolve()), "source_file_sha256": source_hash,
            "extraction_version": extraction_version, "ordering_logic": ordering,
            "duplicate_check": "exact_code_uniqueness", "node_order_hash": order_hash,
        }
        return cls(
            labels=ordered,
            source_kind="non_outcome_metadata",
            source_description=payload["source_description"],
            provenance_hash=sha256_json(payload),
            source_path=payload["source_path"],
            source_file_sha256=source_hash,
            extraction_version=extraction_version,
            ordering_logic=ordering,
            node_order_hash=order_hash,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_kind": self.source_kind,
            "source_description": self.source_description,
            "provenance_hash": self.provenance_hash,
            "source_path": self.source_path,
            "source_file_sha256": self.source_file_sha256,
            "extraction_version": self.extraction_version,
            "ordering_logic": self.ordering_logic,
            "duplicate_check": self.duplicate_check,
            "node_order_hash": self.node_order_hash or sha256_json(list(self.labels)),
            "labels": list(self.labels),
            "max_source_year": self.max_source_year,
            "future_safe": self.future_safe,
            "outer_test_years_used": self.outer_test_years_used,
        }

    @classmethod
    def from_json(cls, path: Path | str) -> "NodeUniverseManifest":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            labels=tuple(value["labels"]),
            source_kind=value["source_kind"],
            source_description=value["source_description"],
            provenance_hash=value["provenance_hash"],
            source_path=value.get("source_path"),
            source_file_sha256=value.get("source_file_sha256"),
            extraction_version=value.get("extraction_version", "unknown"),
            ordering_logic=value.get("ordering_logic", "lexicographic_alpha3"),
            duplicate_check=value.get("duplicate_check", "exact_code_uniqueness"),
            node_order_hash=value.get("node_order_hash", sha256_json(value["labels"])),
            max_source_year=value.get("max_source_year"),
            future_safe=value.get("future_safe"),
            outer_test_years_used=value.get("outer_test_years_used"),
            schema_version=value.get("schema_version", "node_universe_v1"),
        )


def compare_node_order_to_tensors(
    manifest: NodeUniverseManifest,
    graph_dir: Path | str,
    *,
    tensor_names: tuple[str, ...] = ("raw_targets", "observed_mask", "legacy_state", "inference_mask"),
) -> dict[str, Any]:
    """Verify node order and shape against every graph tensor without reading future rows."""
    root = Path(graph_dir)
    n = len(manifest.labels)
    labels_path = root / "node_labels.npy"
    if labels_path.exists():
        actual_labels = tuple(str(value) for value in np.load(labels_path, allow_pickle=False).tolist())
        if actual_labels != manifest.labels:
            raise ArtifactError("node_labels.npy order differs from the node-universe manifest.")
    shape_records: dict[str, list[int]] = {}
    for name in tensor_names:
        filename = ARRAY_FILES[name]
        path = root / filename
        if not path.exists():
            raise ArtifactError(f"Missing tensor required for node-order audit: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if name == "inference_mask":
            expected_shape = (n, n)
            if tuple(array.shape) != expected_shape:
                raise ArtifactError(f"{name} shape {array.shape} does not match node count {n}.")
        else:
            if array.ndim != 3 or tuple(array.shape[1:]) != (n, n):
                raise ArtifactError(f"{name} shape {array.shape} does not match node count {n}.")
        shape_records[name] = list(array.shape)
    return {
        "node_order_hash": manifest.node_order_hash or sha256_json(list(manifest.labels)),
        "node_count": n, "tensor_shapes": shape_records,
        "source_file_sha256": manifest.source_file_sha256,
    }


@dataclass(frozen=True)
class TrainingView:
    """Raw training inputs/state through one fold cutoff; no validation truth."""

    years: tuple[int, ...]
    raw_targets: np.ndarray
    observed_mask: np.ndarray
    finite_state: np.ndarray
    training_edge_mask: np.ndarray
    inference_mask: np.ndarray
    node_labels: tuple[str, ...]

    @property
    def validation(self) -> None:
        raise AttributeError("TrainingView has no validation capability.")


@dataclass(frozen=True)
class PredictionView:
    """Target-free features/state needed to predict one validation year."""

    target_year: int
    previous_year: int
    state_before: np.ndarray
    prediction_eligible: np.ndarray
    node_labels: tuple[str, ...]

    @property
    def raw_targets(self) -> None:
        raise AttributeError("PredictionView never exposes target truth.")

    @property
    def observed_mask(self) -> None:
        raise AttributeError("PredictionView never exposes observation masks.")

    @property
    def scoring(self) -> None:
        raise AttributeError("PredictionView has no scoring capability.")


@dataclass(frozen=True)
class AdapterTrainingView:
    """Training-only projection handed to a model adapter.

    It intentionally omits inference-universe provenance and every validation
    field.  Training truth through the fold cutoff is legitimate supervision;
    withheld truth is never reachable through this object.
    """

    years: tuple[int, ...]
    raw_targets: np.ndarray
    observed_mask: np.ndarray
    finite_state: np.ndarray
    training_edge_mask: np.ndarray
    node_labels: tuple[str, ...]


@dataclass(frozen=True)
class AdapterPredictionView:
    """Target-free prediction inputs for one validation year."""

    target_year: int
    previous_year: int
    state_before: np.ndarray
    prediction_eligible: np.ndarray
    node_labels: tuple[str, ...]
    private_state_applied: bool = False
    previous_lag_source: np.ndarray | None = None


@dataclass(frozen=True)
class ScoringView:
    """Sealed validation truth, opened only after predictions exist."""

    validation_year: int
    raw_targets: np.ndarray
    observed_mask: np.ndarray
    metric_eligible: np.ndarray
    # Optional full-domain fields.  Development fixtures may omit them; the
    # canonical rolling provider populates every field before finalization.
    inference_eligible: np.ndarray | None = None
    world_total: np.ndarray | None = None
    world_total_available: np.ndarray | None = None
    world_mass_eval_eligible: np.ndarray | None = None
    mass_truth: np.ndarray | None = None
    mass_truth_available: np.ndarray | None = None
    mass_truth_source: np.ndarray | None = None
    mass_prediction_eligible: np.ndarray | None = None
    # Fixed scientific eligibility, materialized only by the post-prediction
    # scoring authority.  It is intentionally absent from AdapterPredictionView.
    evaluation_edge_mask: np.ndarray | None = None
    scoring_mode: str | None = None
    mass_prediction_mask_type: np.ndarray | None = None
    expected_corridor_count: np.ndarray | None = None
    observed_expected_corridor_count: np.ndarray | None = None
    missing_expected_corridor_count: np.ndarray | None = None
    expected_bilateral_corridor: np.ndarray | None = None
    current_year_observed_country: np.ndarray | None = None
    current_year_observed_corridor_count: np.ndarray | None = None
    previous_lag_source: np.ndarray | None = None


class ScopedRepository:
    """Read-only source repository with an explicit year capability boundary."""

    def __init__(self, graph_dir: Path | str, *, start_year: int = START_YEAR,
                 node_universe: NodeUniverseManifest | None = None,
                 max_allowed_year: int = 2018) -> None:
        self.graph_dir = Path(graph_dir)
        self.start_year = int(start_year)
        self.max_allowed_year = int(max_allowed_year)
        if self.max_allowed_year >= min(OUTER_TEST_YEARS):
            raise ValueError("ScopedRepository max_allowed_year must be before outer test.")
        self._explicit_node_universe = node_universe is not None
        self.node_universe = node_universe or self._load_proven_node_manifest()
        if self.node_universe.source_kind == "synthetic_fixture" and not self._explicit_node_universe:
            raise ArtifactError("Synthetic node-universe manifests cannot be loaded as production input.")
        compare_node_order_to_tensors(self.node_universe, self.graph_dir)
        self._future_safe_universe = self._validate_inference_universe_provenance()
        self._causal_mask_manifest = self._validate_causal_mask_manifest()

    def _load_proven_node_manifest(self) -> NodeUniverseManifest:
        path = self.graph_dir / "node_universe_manifest.json"
        if not path.exists():
            raise ArtifactError(
                "Missing node_universe_manifest.json. Existing node_labels.npy is not proof "
                "of a non-outcome node universe."
            )
        manifest = NodeUniverseManifest.from_json(path)
        if manifest.source_kind == "pretest_b1_identifier_inventory":
            source = _resolve_provenance_path(self.graph_dir, manifest.source_path)
            if (
                not source.exists()
                or manifest.source_file_sha256 != sha256_file(source)
            ):
                raise ArtifactError("Frozen pretest B.1 node source is stale.")
            raw = json.loads(path.read_text(encoding="utf-8"))
            versioned = _resolve_provenance_path(
                self.graph_dir, raw.get("versioned_universe_manifest")
            )
            completion = versioned.parent / "COMPLETED.json"
            if not versioned.exists() or not completion.exists():
                raise ArtifactError("Versioned pretest universe is incomplete.")
            marker = json.loads(completion.read_text(encoding="utf-8"))
            if marker.get("universe_manifest_sha256") != sha256_file(versioned):
                raise ArtifactError("Versioned pretest universe completion hash mismatch.")
        return manifest

    def _validate_inference_universe_provenance(self) -> bool:
        """Require an independent static-universe audit for production data.

        The canonical creator currently enumerates destinations from the full
        B.1 source, including post-2018 rows.  Until a static replacement or
        an audited historical-only manifest is supplied, using that mask for a
        Plan-1 run would be a future-data leak.  Tiny fixtures are allowed to
        carry the legacy mask because their caller owns the complete fixture.
        """
        manifest_path = self.graph_dir / "inference_universe_manifest.json"
        if self.node_universe.source_kind == "synthetic_fixture":
            return True
        if not manifest_path.exists():
            raise ArtifactError(
                "inference_edge_mask.npy has no independent future-safe provenance. "
                "Provide inference_universe_manifest.json built from static metadata; "
                "the canonical B.1-derived mask is not admissible for Plan 1."
            )
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        required = {
            "source_kind", "source_file_sha256", "node_order_hash", "mask_sha256",
            "max_source_year", "future_safe", "outer_test_years_used",
            "inference_universe_hash",
        }
        if not required <= set(value):
            raise ArtifactError("Inference-universe manifest is incomplete.")
        if (
            value["source_kind"] != "pretest_b1_identifier_inventory"
            or value["future_safe"] is not True
            or value["outer_test_years_used"] is not False
        ):
            raise ArtifactError("Inference universe is not proven independent of outcomes/future years.")
        if int(value["max_source_year"]) != self.max_allowed_year:
            raise ArtifactError("Inference-universe cutoff must be exactly 2018.")
        if value["node_order_hash"] != self.node_universe.node_order_hash:
            raise ArtifactError("Inference-universe node order differs from node manifest.")
        source_path = _resolve_provenance_path(self.graph_dir, value.get("source_path"))
        metadata_path = _resolve_provenance_path(
            self.graph_dir, value.get("static_metadata_path")
        )
        versioned_mask = _resolve_provenance_path(
            self.graph_dir, value.get("versioned_mask_path")
        )
        if (
            not source_path.exists()
            or value["source_file_sha256"] != sha256_file(source_path)
            or not metadata_path.exists()
            or value.get("static_metadata_sha256") != sha256_file(metadata_path)
            or not versioned_mask.exists()
            or sha256_array(
                np.load(versioned_mask, mmap_mode="r", allow_pickle=False)
            )
            != value["mask_sha256"]
        ):
            raise ArtifactError("Inference-universe source/artifact provenance is stale.")
        if value["mask_sha256"] != sha256_array(self._open("inference_mask")):
            raise ArtifactError("Inference-universe mask hash mismatch.")
        return True

    def _validate_causal_mask_manifest(self) -> dict[str, Any]:
        """Validate creator-owned masks once without opening any cutoff file.

        The manifest deliberately lists only Plan-1 cutoffs.  Individual mask
        bytes are checked lazily, so opening a 2015 fold never opens or hashes
        a 2016--2018 file (and cannot touch a post-2018 artifact).
        """
        root = self.graph_dir / CAUSAL_MASK_DIRECTORY
        manifest_path = root / "manifest.json"
        completion_path = root / "COMPLETED.json"
        if not manifest_path.exists() or not completion_path.exists():
            raise ArtifactError(
                "Missing completed creator-owned causal_masks_v1 artifact. "
                "Plan-1 may not substitute training_edge_mask.npy."
            )
        try:
            value = json.loads(manifest_path.read_text(encoding="utf-8"))
            completion = json.loads(completion_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"Cannot read causal-mask manifest: {exc}") from exc
        required = {
            "schema_version", "artifact_version", "completion_status", "supported_cutoff_years",
            "tensor_shape", "tensor_dtype", "node_order_sha256", "files", "input_artifacts",
            "finite_fallback_used", "missing_interpreted_as_zero", "diagonal_exclusion_rule",
            "source_slice_hashes",
            "source_kind", "max_source_year", "future_safe",
            "outer_test_years_used", "node_universe_hash",
            "inference_universe_hash", "inference_mask_sha256",
        }
        if not required <= set(value):
            raise ArtifactError("Causal-mask manifest is incomplete.")
        if value["schema_version"] != CAUSAL_MASK_SCHEMA_VERSION or value["artifact_version"] != CAUSAL_MASK_ARTIFACT_VERSION:
            raise ArtifactError("Unsupported causal-mask artifact version.")
        if value["completion_status"] != "complete" or completion.get("completion_status") != "complete":
            raise ArtifactError("Causal-mask artifact is not complete.")
        if completion.get("manifest_sha256") != sha256_file(manifest_path):
            raise ArtifactError("Causal-mask completion marker hash mismatch.")
        if value["finite_fallback_used"] is not False or value["missing_interpreted_as_zero"] is not False:
            raise ArtifactError("Causal-mask manifest permits fallback or missing-as-zero semantics.")
        if tuple(value["tensor_shape"]) != (len(self.node_universe.labels),) * 2 or value["tensor_dtype"] != "bool":
            raise ArtifactError("Causal-mask tensor shape/dtype differs from the node universe.")
        if value["node_order_sha256"] != sha256_json(list(self.node_universe.labels)):
            raise ArtifactError("Causal-mask node ordering differs from the node-universe manifest.")
        if self.node_universe.source_kind != "synthetic_fixture":
            inference_manifest = json.loads(
                (self.graph_dir / "inference_universe_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            if (
                value["source_kind"] != "pretest_b1_identifier_inventory"
                or value["max_source_year"] != self.max_allowed_year
                or value["future_safe"] is not True
                or value["outer_test_years_used"] is not False
                or value["node_universe_hash"]
                != self.node_universe.provenance_hash
                or value["inference_universe_hash"]
                != inference_manifest["inference_universe_hash"]
                or value["inference_mask_sha256"]
                != inference_manifest["mask_sha256"]
            ):
                raise ArtifactError(
                    "Causal-mask manifest does not reference the exact approved "
                    "pretest node and inference universes."
                )
        cutoffs = tuple(int(year) for year in value["supported_cutoff_years"])
        if not cutoffs or tuple(sorted(set(cutoffs))) != cutoffs or any(year > self.max_allowed_year for year in cutoffs):
            raise ArtifactError("Causal-mask manifest has unsupported or future cutoff years.")
        files = value["files"]
        if not {"training", "reporting"} <= set(files):
            raise ArtifactError("Causal-mask manifest lacks a required mask family.")
        for family in ("training", "reporting"):
            if set(files[family]) != {str(year) for year in cutoffs}:
                raise ArtifactError(f"Causal-mask manifest has incomplete {family} cutoff files.")
        if set(value["source_slice_hashes"]) != {str(year) for year in cutoffs}:
            raise ArtifactError("Causal-mask manifest lacks bounded source provenance.")
        static = value["input_artifacts"].get("static_prediction_universe", {})
        static_path = _resolve_provenance_path(self.graph_dir, static.get("path"))
        if not static_path.exists() or static.get("sha256") != sha256_file(static_path):
            raise ArtifactError("Causal-mask static prediction-universe provenance is stale.")
        if sha256_array(np.load(static_path, mmap_mode="r", allow_pickle=False)) != sha256_array(self._open("inference_mask")):
            raise ArtifactError("Causal-mask static prediction universe differs from inference universe.")
        if self.node_universe.source_kind != "synthetic_fixture":
            for key in ("input_flow", "observation_mask"):
                source_path = _resolve_provenance_path(
                    self.graph_dir,
                    value["input_artifacts"].get(key, {}).get("path"),
                ).resolve()
                if (
                    "pretest_mask_sources_v1" not in source_path.parts
                    or source_path.parent != static_path.resolve().parent
                ):
                    raise ArtifactError(
                        "Production causal masks must use only frozen pretest "
                        "flow/missingness provenance."
                    )
        return value

    def _check_year_range(self, start_year: int, end_year: int) -> tuple[int, int]:
        start, end = int(start_year), int(end_year)
        if start < self.start_year or end < start:
            raise ValueError(f"Invalid source range {start}-{end}.")
        if end > self.max_allowed_year or any(year in OUTER_TEST_YEARS for year in range(start, end + 1)):
            raise ArtifactError(f"Requested year {start}-{end} exceeds this repository capability.")
        return start - self.start_year, end - start + 1

    def _path(self, name: str) -> Path:
        if name not in ARRAY_FILES:
            raise KeyError(f"Unknown scoped source array: {name}")
        path = self.graph_dir / ARRAY_FILES[name]
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    def _open(self, name: str) -> np.ndarray:
        # mmap header access is safe; only the caller's bounded slice is copied.
        return np.load(self._path(name), mmap_mode="r", allow_pickle=False)

    def load_year_slice(self, name: str, start_year: int, end_year: int) -> np.ndarray:
        start_idx, length = self._check_year_range(start_year, end_year)
        array = self._open(name)
        if array.ndim < 1 or array.shape[0] < start_idx + length:
            raise ArtifactError(f"{name} does not cover requested development years.")
        return np.array(array[start_idx:start_idx + length], copy=True)

    def load_static(self, name: str) -> np.ndarray:
        if name != "inference_mask":
            raise KeyError(f"Unknown static source array: {name}")
        if name == "inference_mask" and not self._future_safe_universe:
            raise ArtifactError("Inference universe lacks future-safe provenance.")
        path = self.graph_dir / ARRAY_FILES[name]
        if not path.exists():
            raise FileNotFoundError(path)
        return np.array(self._open(name), copy=True)

    def load_causal_mask(self, family: str, cutoff_year: int) -> np.ndarray:
        """Open and hash only the requested creator-owned cutoff artifact."""
        family_key = {"training": "training", "reporting": "reporting"}.get(str(family))
        if family_key is None:
            raise KeyError(f"Unknown causal-mask family: {family}")
        cutoff = int(cutoff_year)
        record = self._causal_mask_manifest["files"][family_key].get(str(cutoff))
        if record is None:
            raise ArtifactError(f"Causal {family_key} mask is unavailable for cutoff {cutoff}.")
        root = (self.graph_dir / CAUSAL_MASK_DIRECTORY).resolve()
        path = root / str(record.get("path", ""))
        if root not in path.resolve().parents or not path.exists():
            raise ArtifactError("Causal-mask manifest points outside its artifact root or to a missing file.")
        if record.get("sha256") != sha256_file(path):
            raise ArtifactError(f"Causal {family_key} mask hash mismatch for cutoff {cutoff}.")
        source = self._causal_mask_manifest["source_slice_hashes"][str(cutoff)]
        flows = self.load_year_slice("raw_targets", self.start_year, cutoff)
        observed = self.load_year_slice("observed_mask", self.start_year, cutoff).astype(bool)
        if source.get("flows_through_cutoff") != hashlib.sha256(np.ascontiguousarray(flows).tobytes()).hexdigest():
            raise ArtifactError(f"Causal mask source-flow provenance is stale for cutoff {cutoff}.")
        if source.get("observed_through_cutoff") != hashlib.sha256(np.ascontiguousarray(observed).tobytes()).hexdigest():
            raise ArtifactError(f"Causal mask observation provenance is stale for cutoff {cutoff}.")
        value = np.load(path, allow_pickle=False).astype(bool, copy=False)
        expected_shape = tuple(self._causal_mask_manifest["tensor_shape"])
        if value.shape != expected_shape or int(value.sum()) != int(record.get("true_count", -1)):
            raise ArtifactError(f"Causal {family_key} mask is malformed for cutoff {cutoff}.")
        if np.any(np.diag(value)) or np.any(value & ~self.load_static("inference_mask")):
            raise ArtifactError(f"Causal {family_key} mask violates the static prediction universe.")
        return np.array(value, copy=True)

    def data_fingerprint(self, *, start_year: int, end_year: int, mask_cutoff_year: int) -> str:
        """Hash only permitted array slices and non-future metadata."""
        self._check_year_range(start_year, end_year)
        parts = {
            name: sha256_array(self.load_year_slice(name, start_year, end_year))
            for name in ("raw_targets", "observed_mask", "legacy_state", "world_totals", "world_available")
        }
        parts["inference_mask"] = sha256_array(self.load_static("inference_mask"))
        parts["causal_training_mask"] = sha256_array(self.load_causal_mask("training", mask_cutoff_year))
        parts["causal_reporting_mask"] = sha256_array(self.load_causal_mask("reporting", mask_cutoff_year))
        parts["years"] = list(range(start_year, end_year + 1))
        parts["node_universe"] = self.node_universe.provenance_hash
        return sha256_json(parts)

    def open_training_view(self, fold: DevelopmentFold) -> TrainingView:
        self._check_year_range(self.start_year, fold.train_end_year)
        raw = self.load_year_slice("raw_targets", self.start_year, fold.train_end_year)
        observed = self.load_year_slice("observed_mask", self.start_year, fold.train_end_year).astype(bool)
        legacy = self.load_year_slice("legacy_state", self.start_year, fold.train_end_year)
        inference = self.load_static("inference_mask").astype(bool)
        canonical_training = self.load_causal_mask("training", fold.train_end_year)
        if raw.shape[1:] != inference.shape:
            raise ArtifactError("Target and inference-mask node shapes differ.")
        finite_state = np.where(observed, raw, legacy)
        if not np.all(np.isfinite(finite_state)):
            raise ArtifactError("Fold training state contains non-finite values.")
        if canonical_training.shape != inference.shape:
            raise ArtifactError("Canonical training mask and inference mask differ in shape.")
        # Creator-owned historical membership is authoritative.  It is never
        # reconstructed from finite fallback state in a Plan-1 consumer.
        training_mask = canonical_training.copy()
        if np.any(training_mask & ~inference):
            raise ArtifactError("Canonical training mask is not a subset of inference universe.")
        return TrainingView(
            years=tuple(range(self.start_year, fold.train_end_year + 1)),
            raw_targets=raw,
            observed_mask=observed,
            finite_state=finite_state,
            training_edge_mask=training_mask,
            inference_mask=inference,
            node_labels=self.node_universe.labels,
        )

    def open_prediction_view(self, fold: DevelopmentFold) -> PredictionView:
        training = self.open_training_view(fold)
        eligible = training.inference_mask.copy()
        state_before = training.finite_state[-1].copy()
        return PredictionView(
            target_year=fold.validation_year,
            previous_year=fold.train_end_year,
            state_before=state_before,
            prediction_eligible=eligible,
            node_labels=training.node_labels,
        )

    def open_scoring_view(self, fold: DevelopmentFold, *, predictions_materialized: bool,
                          metric_eligible: np.ndarray) -> ScoringView:
        if not predictions_materialized:
            raise ArtifactError("Validation scoring truth remains sealed until predictions exist.")
        self._check_year_range(fold.validation_year, fold.validation_year)
        raw = self.load_year_slice("raw_targets", fold.validation_year, fold.validation_year)[0]
        observed = self.load_year_slice("observed_mask", fold.validation_year, fold.validation_year)[0].astype(bool)
        mask = np.asarray(metric_eligible, dtype=bool)
        if mask.shape != raw.shape or np.any(mask & ~observed):
            raise ArtifactError("Scoring metric mask is not validation-local observed truth.")
        return ScoringView(fold.validation_year, raw, observed, mask)
