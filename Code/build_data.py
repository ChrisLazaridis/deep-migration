"""Build missingness-aware OECD B.1 nationality-destination graph artifacts.

OECD B.1 measures inflows of foreign population by nationality into a
reporting destination.  It is not a previous-residence origin-destination
migration-flow target.  This script is intentionally the only writer of the
raw target, mask, World-total, and coverage-audit artifacts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from project_paths import DATA_DIR, GRAPH_DATA_DIR, ISO_LOOKUP_PATH, configured_temporary_root
from Scientific_Protocol.artifacts import ArtifactError, sha256_array
from Scientific_Protocol.methodology_artifacts import methodology_json_dumps


BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = DATA_DIR / "OECD.csv"
ISO_LOOKUP_CSV = ISO_LOOKUP_PATH
GRAPH_DIR = GRAPH_DATA_DIR
REQUIRED_COLUMNS = (
    "REF_AREA", "CITIZENSHIP", "MEASURE", "UNIT_MEASURE", "UNIT_MULT",
    "TIME_PERIOD", "OBS_VALUE",
)
# Only rows carrying one of these OECD World/Total identifiers may become
# destination-year mass metadata.  They are never graph nodes.
WORLD_CODES = {"W", "TOT", "TOTAL", "_T"}
# Retained solely for backwards-compatible public constants.  Filtering is
# deliberately based on the complete repository ISO lookup below, not this
# incomplete hand-maintained list.
AGGREGATE_CODES = {
    "W", "TOT", "_T", "EU28", "EU27", "EU15", "OHE", "TOT_INT", "TOTAL",
    "UNK", "STATELESS", "STATLESS", "EEA", "W_X", "G20", "OECD", "G7", "NON_EU",
}
START_YEAR = 1995
TEST_WINDOW = 5
EXCLUDED_TRAINING_DESTINATIONS = {"CRI", "COL", "LTU", "LVA", "EST", "ISR", "SVN"}
CAUSAL_MASK_SCHEMA_VERSION = "causal_masks_schema_v1"
CAUSAL_MASK_ARTIFACT_VERSION = "causal_masks_v1"
PLAN1_FINAL_CUTOFF = 2018


def _sha256_file(path: Path) -> str:
    """Hash bytes without loading a potentially large artifact into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a JSON artifact atomically; callers control completion ordering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _atomic_save_npy(path: Path, value: np.ndarray) -> None:
    """Atomically publish one independently-addressable mask file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, value, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _normalise_cutoffs(cutoffs: Iterable[int], years: Iterable[int]) -> tuple[int, ...]:
    available = {int(year) for year in years}
    requested = tuple(sorted({int(year) for year in cutoffs}))
    if not requested:
        raise ValueError("At least one causal-mask cutoff is required.")
    unsupported = [year for year in requested if year not in available]
    if unsupported:
        raise ValueError(f"Causal-mask cutoffs are absent from the source calendar: {unsupported}")
    future = [year for year in requested if year > PLAN1_FINAL_CUTOFF]
    if future:
        raise ValueError(
            "Plan-1 causal-mask artifacts must not contain post-2018 files: "
            f"{future}"
        )
    return requested


def causal_training_edge_mask(
    flows: np.ndarray,
    observed_mask: np.ndarray,
    static_prediction_universe: np.ndarray,
    years: Iterable[int],
    cutoff_year: int,
) -> np.ndarray:
    """Direct-observation, positive-history supervision membership through cutoff.

    Finite fallback state never enters this computation.  The caller supplies
    only original B.1 flows and their observation provenance.
    """
    years_tuple = tuple(int(year) for year in years)
    cutoff_index = years_tuple.index(int(cutoff_year))
    flows = np.asarray(flows)
    observed = np.asarray(observed_mask, dtype=bool)
    universe = np.asarray(static_prediction_universe, dtype=bool)
    if flows.shape != observed.shape or flows.ndim != 3 or flows.shape[1:] != universe.shape:
        raise ValueError("Causal training-mask inputs have incompatible shapes.")
    # Existing positive historical-activity semantics: a directly observed
    # positive flow has occurred at least once.  Missing values and finite
    # fallback values cannot establish membership.
    active = (observed[: cutoff_index + 1] & (flows[: cutoff_index + 1] > 0)).any(axis=0)
    result = universe & active
    np.fill_diagonal(result, False)
    return result.astype(bool, copy=False)


def causal_reporting_expectation_mask(
    observed_mask: np.ndarray,
    static_prediction_universe: np.ndarray,
    years: Iterable[int],
    cutoff_year: int,
) -> np.ndarray:
    """Direct-reporting membership through cutoff; observed zeros count."""
    years_tuple = tuple(int(year) for year in years)
    cutoff_index = years_tuple.index(int(cutoff_year))
    observed = np.asarray(observed_mask, dtype=bool)
    universe = np.asarray(static_prediction_universe, dtype=bool)
    if observed.ndim != 3 or observed.shape[1:] != universe.shape:
        raise ValueError("Causal reporting-mask inputs have incompatible shapes.")
    result = universe & observed[: cutoff_index + 1].any(axis=0)
    np.fill_diagonal(result, False)
    return result.astype(bool, copy=False)


def preview_causal_mask_artifacts(
    *,
    flows: np.ndarray,
    observed_mask: np.ndarray,
    static_prediction_universe: np.ndarray,
    years: Iterable[int],
    cutoffs: Iterable[int],
) -> dict[str, dict[str, int]]:
    """Compute counts only.  Used by the production command before writing."""
    years_tuple = tuple(int(year) for year in years)
    result: dict[str, dict[str, int]] = {"training": {}, "reporting": {}}
    for cutoff in _normalise_cutoffs(cutoffs, years_tuple):
        result["training"][str(cutoff)] = int(
            causal_training_edge_mask(flows, observed_mask, static_prediction_universe, years_tuple, cutoff).sum()
        )
        result["reporting"][str(cutoff)] = int(
            causal_reporting_expectation_mask(observed_mask, static_prediction_universe, years_tuple, cutoff).sum()
        )
    return result


def write_causal_mask_artifacts(
    *,
    flows: np.ndarray,
    observed_mask: np.ndarray,
    static_prediction_universe: np.ndarray,
    years: Iterable[int],
    node_labels: Iterable[str],
    output_root: Path | str,
    input_flow_path: Path | str,
    observation_mask_path: Path | str,
    static_prediction_universe_path: Path | str,
    node_order_path: Path | str,
    cutoffs: Iterable[int] = tuple(range(START_YEAR, PLAN1_FINAL_CUTOFF + 1)),
    regenerate: bool = False,
    universe_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Publish authoritative versioned causal masks, or refuse unsafe overwrite.

    This is intentionally separate from legacy global masks.  Consumers can
    open exactly one cutoff file and validate it against this manifest without
    touching data beyond the development calendar.
    """
    root = Path(output_root)
    manifest_path = root / "manifest.json"
    completion_path = root / "COMPLETED.json"
    if completion_path.exists() and not regenerate:
        raise FileExistsError(
            f"Refusing to overwrite completed causal-mask artifact {root}; "
            "choose a new versioned output root or pass regenerate=True."
        )
    if manifest_path.exists() and not regenerate:
        raise FileExistsError(
            f"Refusing to overwrite existing causal-mask manifest {manifest_path}."
        )
    root.mkdir(parents=True, exist_ok=True)
    years_tuple = tuple(int(year) for year in years)
    labels = tuple(str(label) for label in node_labels)
    flows = np.asarray(flows)
    observed = np.asarray(observed_mask, dtype=bool)
    universe = np.asarray(static_prediction_universe, dtype=bool)
    if flows.shape != observed.shape or flows.ndim != 3 or flows.shape[1:] != universe.shape:
        raise ValueError("Causal-mask source tensors have incompatible shapes.")
    if len(labels) != universe.shape[0] or universe.shape[0] != universe.shape[1]:
        raise ValueError("Node ordering and static prediction universe have incompatible shapes.")
    requested_cutoffs = _normalise_cutoffs(cutoffs, years_tuple)
    source_paths = {
        "input_flow": Path(input_flow_path),
        "observation_mask": Path(observation_mask_path),
        "static_prediction_universe": Path(static_prediction_universe_path),
        "node_order": Path(node_order_path),
    }
    for label, path in source_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Causal-mask {label} artifact is missing: {path}")
    # Do not permit a manifest to name authoritative inputs while masks were
    # calculated from unrelated in-memory arrays.  This identity gate is what
    # makes downstream hash validation scientifically meaningful.
    disk_flows = np.load(source_paths["input_flow"], mmap_mode="r", allow_pickle=False)
    disk_observed = np.load(source_paths["observation_mask"], mmap_mode="r", allow_pickle=False)
    disk_universe = np.load(source_paths["static_prediction_universe"], mmap_mode="r", allow_pickle=False)
    disk_labels = tuple(str(label) for label in np.load(source_paths["node_order"], allow_pickle=False).tolist())
    if not np.array_equal(flows, disk_flows, equal_nan=True):
        raise ValueError("Causal-mask flows do not match the declared input-flow artifact.")
    if not np.array_equal(observed, disk_observed.astype(bool, copy=False)):
        raise ValueError("Causal-mask observation provenance does not match the declared artifact.")
    if not np.array_equal(universe, disk_universe.astype(bool, copy=False)):
        raise ValueError("Causal-mask static universe does not match the declared artifact.")
    if labels != disk_labels:
        raise ValueError("Causal-mask node ordering does not match the declared node-order artifact.")

    files: dict[str, dict[str, dict[str, Any]]] = {"training": {}, "reporting": {}}
    source_slice_hashes: dict[str, dict[str, str]] = {}
    counts = preview_causal_mask_artifacts(
        flows=flows, observed_mask=observed, static_prediction_universe=universe,
        years=years_tuple, cutoffs=requested_cutoffs,
    )
    for cutoff in requested_cutoffs:
        training = causal_training_edge_mask(flows, observed, universe, years_tuple, cutoff)
        reporting = causal_reporting_expectation_mask(observed, universe, years_tuple, cutoff)
        training_path = root / "training" / f"training_edge_mask_{cutoff}.npy"
        reporting_path = root / "reporting" / f"reporting_expectation_mask_{cutoff}.npy"
        _atomic_save_npy(training_path, training)
        _atomic_save_npy(reporting_path, reporting)
        files["training"][str(cutoff)] = {
            "path": str(training_path.relative_to(root)), "sha256": _sha256_file(training_path),
            "true_count": int(training.sum()),
        }
        files["reporting"][str(cutoff)] = {
            "path": str(reporting_path.relative_to(root)), "sha256": _sha256_file(reporting_path),
            "true_count": int(reporting.sum()),
        }
        cutoff_index = years_tuple.index(cutoff)
        source_slice_hashes[str(cutoff)] = {
            "flows_through_cutoff": hashlib.sha256(
                np.ascontiguousarray(flows[:cutoff_index + 1]).tobytes()
            ).hexdigest(),
            "observed_through_cutoff": hashlib.sha256(
                np.ascontiguousarray(observed[:cutoff_index + 1]).tobytes()
            ).hexdigest(),
        }

    script_path = Path(__file__).resolve()
    manifest: dict[str, Any] = {
        "schema_version": CAUSAL_MASK_SCHEMA_VERSION,
        "artifact_version": CAUSAL_MASK_ARTIFACT_VERSION,
        "creator_script_path": str(script_path),
        "creator_source_sha256": _sha256_file(script_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "completion_status": "complete",
        "input_artifacts": {
            key: {"path": str(path.resolve()), "sha256": _sha256_file(path)}
            for key, path in source_paths.items()
        },
        "supported_cutoff_years": list(requested_cutoffs),
        "tensor_shape": list(universe.shape),
        "tensor_dtype": "bool",
        "node_order": list(labels),
        "node_order_sha256": hashlib.sha256(
            (json.dumps(list(labels), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        ).hexdigest(),
        "training_mask_definition": (
            "static prediction universe AND non-diagonal AND at least one directly observed "
            "strictly positive B.1 flow at or before cutoff"
        ),
        "reporting_expectation_mask_definition": (
            "static prediction universe AND non-diagonal AND at least one directly observed "
            "B.1 value (including zero) at or before cutoff"
        ),
        "finite_fallback_used": False,
        "missing_interpreted_as_zero": False,
        "diagonal_exclusion_rule": "all self edges false",
        "counts": counts,
        "files": files,
        "source_slice_hashes": source_slice_hashes,
        "source_kind": (
            universe_provenance or {}
        ).get("source_kind", "synthetic_fixture"),
        "max_source_year": (
            universe_provenance or {}
        ).get("max_source_year", PLAN1_FINAL_CUTOFF),
        "future_safe": (universe_provenance or {}).get("future_safe", True),
        "outer_test_years_used": (
            universe_provenance or {}
        ).get("outer_test_years_used", False),
        "node_universe_hash": (
            universe_provenance or {}
        ).get("node_universe_hash"),
        "inference_universe_hash": (
            universe_provenance or {}
        ).get("inference_universe_hash"),
        "inference_mask_sha256": sha256_array(universe),
    }
    _atomic_write_json(manifest_path, manifest)
    _atomic_write_json(completion_path, {
        "schema_version": CAUSAL_MASK_SCHEMA_VERSION,
        "artifact_version": CAUSAL_MASK_ARTIFACT_VERSION,
        "manifest_sha256": _sha256_file(manifest_path),
        "completion_status": "complete",
    })
    return manifest


def write_causal_masks_from_pretest_extract(
    *,
    frozen_root: Path | str,
    static_metadata: Path | str,
    graph_dir: Path | str,
    output_root: Path | str,
    cutoffs: Iterable[int] = tuple(range(START_YEAR, PLAN1_FINAL_CUTOFF + 1)),
    regenerate: bool = False,
) -> dict[str, Any]:
    """Build creator-owned masks solely from frozen B.1 pretest rows."""
    from Scientific_Protocol.pretest_b1 import (
        REQUIRED_COLUMNS as PRETEST_COLUMNS,
        _validate_frozen_root,
        derive_pretest_universe,
    )

    extract_path, extract_manifest = _validate_frozen_root(frozen_root)
    universe_record = derive_pretest_universe(frozen_root, static_metadata)
    universe = universe_record["mask"]
    labels = tuple(universe_record["node_labels"])
    node_index = {label: index for index, label in enumerate(labels)}
    years = tuple(range(START_YEAR, PLAN1_FINAL_CUTOFF + 1))
    year_index = {year: index for index, year in enumerate(years)}
    frame = pd.read_csv(extract_path, usecols=list(PRETEST_COLUMNS), low_memory=False)
    frame["REF_AREA"] = _normalise_codes(frame["REF_AREA"])
    frame["CITIZENSHIP"] = _normalise_codes(frame["CITIZENSHIP"])
    frame["TIME_PERIOD"] = pd.to_numeric(
        frame["TIME_PERIOD"], errors="raise"
    ).astype(int)
    frame["value_persons"] = (
        pd.to_numeric(frame["OBS_VALUE"], errors="coerce")
        * _validate_person_units(frame)
    )
    bilateral = frame.loc[
        frame["REF_AREA"].isin(node_index)
        & frame["CITIZENSHIP"].isin(node_index)
        & frame["REF_AREA"].ne(frame["CITIZENSHIP"])
    ].copy()
    bilateral = _deduplicate_exact(
        bilateral,
        ["REF_AREA", "CITIZENSHIP", "TIME_PERIOD"],
        "pretest bilateral",
    )
    flows = np.full((len(years), len(labels), len(labels)), np.nan, dtype=np.float32)
    observed = np.zeros_like(flows, dtype=bool)
    for row in bilateral.itertuples(index=False):
        if np.isfinite(row.value_persons):
            t = year_index[int(row.TIME_PERIOD)]
            source = node_index[str(row.CITIZENSHIP)]
            destination = node_index[str(row.REF_AREA)]
            flows[t, source, destination] = float(row.value_persons)
            observed[t, source, destination] = True

    graph_dir = Path(graph_dir).resolve()
    source_root = (
        graph_dir
        / "pretest_mask_sources_v1"
        / extract_manifest["extract_sha256"]
    )
    source_marker = source_root / "COMPLETED.json"
    source_root.mkdir(parents=True, exist_ok=True)
    source_paths = {
        "flows": source_root / "bilateral_target_flows_through_2018.npy",
        "observed": source_root / "bilateral_target_observed_mask_through_2018.npy",
        "universe": source_root / "inference_edge_mask.npy",
        "labels": source_root / "node_labels.npy",
    }
    if source_marker.exists() and not regenerate:
        for path in source_paths.values():
            if not path.exists():
                raise ArtifactError("Completed pretest mask-source artifact is incomplete.")
        disk_flows = np.load(source_paths["flows"], allow_pickle=False)
        disk_observed = np.load(source_paths["observed"], allow_pickle=False)
        if not np.array_equal(disk_flows, flows, equal_nan=True) or not np.array_equal(
            disk_observed.astype(bool), observed
        ):
            raise ArtifactError("Frozen pretest mask-source artifact is stale.")
    else:
        _atomic_save_npy(source_paths["flows"], flows)
        _atomic_save_npy(source_paths["observed"], observed)
        _atomic_save_npy(source_paths["universe"], universe)
        _atomic_save_npy(source_paths["labels"], np.asarray(labels))
        source_manifest_path = source_root / "manifest.json"
        _atomic_write_json(
            source_manifest_path,
            {
                "schema_version": "pretest_mask_sources_v1",
                "source_kind": "pretest_b1_identifier_inventory",
                "frozen_extract_path": str(extract_path.resolve()),
                "frozen_extract_sha256": extract_manifest["extract_sha256"],
                "allowed_source_year_range": [START_YEAR, PLAN1_FINAL_CUTOFF],
                "max_source_year": PLAN1_FINAL_CUTOFF,
                "future_safe": True,
                "outer_test_years_used": False,
                "node_universe_hash": universe_record["node_universe_hash"],
                "inference_universe_hash": universe_record[
                    "inference_universe_hash"
                ],
                "artifact_hashes": {
                    key: _sha256_file(path) for key, path in source_paths.items()
                },
                "completion_status": "complete",
            },
        )
        _atomic_write_json(
            source_marker,
            {
                "schema_version": "pretest_mask_sources_v1",
                "manifest_sha256": _sha256_file(source_manifest_path),
                "completion_status": "complete",
            },
        )
    return write_causal_mask_artifacts(
        flows=flows,
        observed_mask=observed,
        static_prediction_universe=universe,
        years=years,
        node_labels=labels,
        output_root=output_root,
        input_flow_path=source_paths["flows"],
        observation_mask_path=source_paths["observed"],
        static_prediction_universe_path=source_paths["universe"],
        node_order_path=source_paths["labels"],
        cutoffs=cutoffs,
        regenerate=regenerate,
        universe_provenance=universe_record,
    )


def write_causal_masks_from_graph_artifacts(
    *, graph_dir: Path | str, static_prediction_universe_path: Path | str,
    output_root: Path | str, cutoffs: Iterable[int], regenerate: bool = False,
) -> dict[str, Any]:
    """Canonical creator entry point using only direct-flow/provenance arrays."""
    graph_dir = Path(graph_dir)
    flow_path = graph_dir / "bilateral_target_flows.npy"
    observed_path = graph_dir / "bilateral_target_observed_mask.npy"
    node_path = graph_dir / "node_labels.npy"
    flows = np.load(flow_path, mmap_mode="r", allow_pickle=False)
    observed = np.load(observed_path, mmap_mode="r", allow_pickle=False)
    universe = np.load(static_prediction_universe_path, mmap_mode="r", allow_pickle=False)
    years = tuple(range(START_YEAR, START_YEAR + flows.shape[0]))
    return write_causal_mask_artifacts(
        flows=flows, observed_mask=observed, static_prediction_universe=universe,
        years=years, node_labels=np.load(node_path, allow_pickle=False).tolist(),
        output_root=output_root, input_flow_path=flow_path, observation_mask_path=observed_path,
        static_prediction_universe_path=static_prediction_universe_path, node_order_path=node_path,
        cutoffs=cutoffs, regenerate=regenerate,
    )


def _normalise_codes(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper().replace({"XKV": "XKX"})


def _load_accepted_country_codes(lookup_path: Path = ISO_LOOKUP_CSV) -> set[str]:
    """Load the repository's ISO-3 node universe rather than trusting code shape."""
    lookup_path = Path(lookup_path)
    if not lookup_path.exists():
        raise FileNotFoundError(
            f"Missing repository ISO lookup required for graph-node validation: {lookup_path}"
        )
    lookup = pd.read_csv(lookup_path, usecols=["Alpha-3 code"])
    codes = set(_normalise_codes(lookup["Alpha-3 code"]).dropna())
    if not codes:
        raise ValueError("Repository ISO lookup contains no accepted Alpha-3 country codes.")
    return codes


def _aggregate_code_audit(
    b11: pd.DataFrame,
    accepted_country_codes: set[str],
) -> pd.DataFrame:
    """Audit every excluded non-country source/destination code in raw B.1."""
    rows = []
    for dimension, column in (("citizenship", "CITIZENSHIP"), ("reporting_destination", "REF_AREA")):
        excluded = b11.loc[~b11[column].isin(accepted_country_codes)]
        for raw_code, group in excluded.groupby(column, sort=True, dropna=False):
            raw_code = str(raw_code)
            is_verified_world = dimension == "citizenship" and raw_code in WORLD_CODES
            rows.append(
                {
                    "raw_code": raw_code,
                    "dimension": dimension,
                    "row_count": int(len(group)),
                    "years": ",".join(str(year) for year in sorted(group["TIME_PERIOD"].unique())),
                    "destinations": ",".join(sorted(group["REF_AREA"].astype(str).unique())),
                    "exclusion_reason": (
                        "verified_world_total_metadata_not_graph_node"
                        if is_verified_world
                        else "not_in_repository_accepted_country_code_mapping"
                    ),
                    "used_as_graph_node": False,
                    "used_as_world_metadata": bool(is_verified_world),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "raw_code", "dimension", "row_count", "years", "destinations",
            "exclusion_reason", "used_as_graph_node", "used_as_world_metadata",
        ],
    )


def _validate_person_units(frame: pd.DataFrame) -> pd.Series:
    """Return the numeric conversion to persons after validating OECD metadata."""
    units = frame["UNIT_MEASURE"].astype(str).str.strip().str.upper()
    multipliers = pd.to_numeric(frame["UNIT_MULT"], errors="coerce")
    if multipliers.isna().any():
        raise ValueError("B.1 UNIT_MULT contains missing or non-numeric values.")
    unsupported = sorted(units[units != "PS"].unique())
    if unsupported:
        raise ValueError(f"Unsupported B.1 unit(s); expected persons (PS), found {unsupported}.")
    return np.power(10.0, multipliers.to_numpy(dtype=float))


def _deduplicate_exact(frame: pd.DataFrame, keys: list[str], label: str) -> pd.DataFrame:
    """Deduplicate exactly-equal rows; fail on conflicting source values."""
    duplicated = frame.duplicated(keys, keep=False)
    if not duplicated.any():
        return frame
    conflicting_keys = []
    for key, group in frame.loc[duplicated].groupby(keys, dropna=False, sort=False):
        values = group["value_persons"].to_numpy(dtype=float)
        if np.isnan(values).all():
            continue
        if np.isfinite(values).all() and np.allclose(values, values[0], rtol=0.0, atol=0.0):
            continue
        conflicting_keys.append(key)
    if conflicting_keys:
        raise ValueError(
            f"Conflicting duplicate {label} records; first keys: {conflicting_keys[:5]}."
        )
    removed = int(frame.duplicated(keys, keep="first").sum())
    print(f"[Audit] removed {removed} exactly-equal duplicate {label} rows.")
    return frame.drop_duplicates(keys, keep="first")


def _assert_existing_training_mask(
    graph_dir: Path,
    labels: list[str],
    training_edge_mask: np.ndarray,
) -> None:
    """Protect the existing training-edge universe during a regenerated build."""
    old_mask_path = graph_dir / "valid_edge_mask.npy"
    old_labels_path = graph_dir / "node_labels.npy"
    if not old_mask_path.exists() or not old_labels_path.exists():
        return
    old_mask = np.load(old_mask_path).astype(bool)
    old_labels = np.asarray(np.load(old_labels_path, allow_pickle=True)).astype(str)
    new_index = {label: index for index, label in enumerate(labels)}
    if list(old_labels) == labels:
        if not np.array_equal(old_mask, training_edge_mask):
            raise AssertionError("Refusing to change existing valid_edge_mask training semantics.")
        return
    common = [label for label in old_labels if label in new_index]
    old_indices = [int(np.where(old_labels == label)[0][0]) for label in common]
    new_indices = [new_index[label] for label in common]
    if not np.array_equal(
        old_mask[np.ix_(old_indices, old_indices)],
        training_edge_mask[np.ix_(new_indices, new_indices)],
    ):
        raise AssertionError(
            "Refusing to change existing valid_edge_mask semantics on the prior node universe."
        )


def _coverage_audit(
    years: list[int],
    destinations: list[str],
    node_to_idx: dict[str, int],
    targets: np.ndarray,
    observed_mask: np.ndarray,
    inference_mask: np.ndarray,
    world_totals: np.ndarray,
    world_available: np.ndarray,
    expected_reporting_mask: np.ndarray,
    comparable_mass_truth: np.ndarray,
    comparable_mass_available: np.ndarray,
    comparable_mass_source: np.ndarray,
    comparable_mass_prediction_mask_type: np.ndarray,
    expected_corridor_count: np.ndarray,
    observed_expected_corridor_count: np.ndarray,
    missing_expected_corridor_count: np.ndarray,
    excluded_aggregate_present: np.ndarray,
) -> pd.DataFrame:
    """Destination-year audit for raw B.1 coverage and comparable mass truth."""
    rows = []
    for t, year in enumerate(years):
        for destination in destinations:
            destination_idx = node_to_idx[destination]
            eligible = inference_mask[:, destination_idx]
            observed = observed_mask[t, :, destination_idx] & eligible
            missing = ~observed_mask[t, :, destination_idx] & eligible
            observed_sum = float(targets[t, :, destination_idx][observed].sum())
            world_total = world_totals[t, destination_idx]
            source = str(comparable_mass_source[t, destination_idx])
            expected = expected_reporting_mask[:, destination_idx]
            observed_expected_sum = float(
                targets[t, :, destination_idx][expected & observed_mask[t, :, destination_idx]].sum()
            )
            notes = {
                "complete_bilateral_sum": (
                    "All pre-test expected nationality rows are observed; comparable truth and "
                    "prediction both use all directly observed legitimate nationality rows this year."
                ),
                "world_fallback_incomplete_bilateral": (
                    "At least one pre-test expected nationality row is missing; raw OECD World "
                    "metadata is truth and prediction uses the full inference mask."
                ),
                "mass_truth_unavailable": (
                    "At least one pre-test expected nationality row is missing and no raw OECD "
                    "World metadata is available; no comparable mass metric is emitted."
                ),
                "mass_truth_unavailable_no_pretest_reporting": (
                    "Raw OECD World metadata exists but no pre-test bilateral nationality universe "
                    "can be defined; no comparable mass metric is emitted."
                    if world_available[t, destination_idx]
                    else "No pre-test bilateral nationality universe can be defined; no comparable "
                    "mass metric is emitted."
                ),
            }[source]
            rows.append(
                {
                    "year": year,
                    "destination": destination,
                    "expected_corridor_count": int(expected_corridor_count[t, destination_idx]),
                    "observed_expected_corridor_count": int(
                        observed_expected_corridor_count[t, destination_idx]
                    ),
                    "missing_expected_corridor_count": int(
                        missing_expected_corridor_count[t, destination_idx]
                    ),
                    "complete_expected_reporting": source == "complete_bilateral_sum",
                    "observed_expected_sum": observed_expected_sum,
                    "world_total": world_total,
                    "world_total_available": bool(world_available[t, destination_idx]),
                    "mass_truth": comparable_mass_truth[t, destination_idx],
                    "mass_truth_available": bool(comparable_mass_available[t, destination_idx]),
                    "mass_truth_source": source,
                    "prediction_mask_type": str(
                        comparable_mass_prediction_mask_type[t, destination_idx]
                    ),
                    "excluded_aggregate_codes_present": bool(
                        excluded_aggregate_present[t, destination_idx]
                    ),
                    "observed_bilateral_sum": observed_sum,
                    "observed_bilateral_count": int(observed.sum()),
                    "missing_bilateral_count": int(missing.sum()),
                    "inference_pair_count": int(eligible.sum()),
                    "observed_sum_divided_by_world": (
                        observed_sum / world_total
                        if np.isfinite(world_total) and world_total > 0
                        else np.nan
                    ),
                    "unit": "persons (PS x 10**UNIT_MULT)",
                    "status": source,
                    "notes": notes,
                }
            )
    return pd.DataFrame(rows)


def _build_comparable_mass_artifacts(
    years: list[int],
    targets: np.ndarray,
    observed_mask: np.ndarray,
    inference_mask: np.ndarray,
    world_totals: np.ndarray,
    world_available: np.ndarray,
) -> dict[str, np.ndarray]:
    """Create the fixed pre-test comparable-mass contract once per graph build."""
    if 2018 not in years:
        raise ValueError("Comparable mass requires the fixed pre-test cutoff year 2018.")
    cutoff_idx = years.index(2018)
    expected = observed_mask[: cutoff_idx + 1].any(axis=0) & inference_mask
    np.fill_diagonal(expected, False)
    if np.any(expected & ~inference_mask):
        raise AssertionError("Expected reporting mask must be a subset of inference edges.")

    t_steps, n_nodes, _ = targets.shape
    expected_count_by_destination = expected.sum(axis=0).astype(np.int32)
    expected_count = np.broadcast_to(expected_count_by_destination, (t_steps, n_nodes)).copy()
    observed_expected_count = np.zeros((t_steps, n_nodes), dtype=np.int32)
    missing_expected_count = np.zeros((t_steps, n_nodes), dtype=np.int32)
    truth = np.full((t_steps, n_nodes), np.nan, dtype=np.float32)
    available = np.zeros((t_steps, n_nodes), dtype=bool)
    source = np.full(
        (t_steps, n_nodes),
        "mass_truth_unavailable_no_pretest_reporting",
        dtype="<U64",
    )
    prediction_mask_type = np.full((t_steps, n_nodes), "unavailable", dtype="<U40")

    for t in range(t_steps):
        for destination in range(n_nodes):
            expected_for_destination = expected[:, destination]
            count = int(expected_count_by_destination[destination])
            observed_expected = expected_for_destination & observed_mask[t, :, destination]
            observed_count = int(observed_expected.sum())
            missing_count = count - observed_count
            observed_expected_count[t, destination] = observed_count
            missing_expected_count[t, destination] = missing_count
            if count > 0 and missing_count == 0:
                current_observed_country = observed_mask[t, :, destination] & inference_mask[:, destination]
                source[t, destination] = "complete_bilateral_sum"
                prediction_mask_type[t, destination] = "current_year_observed_country_mask"
                truth[t, destination] = float(targets[t, current_observed_country, destination].sum())
                available[t, destination] = True
            elif count > 0 and missing_count > 0 and world_available[t, destination]:
                source[t, destination] = "world_fallback_incomplete_bilateral"
                prediction_mask_type[t, destination] = "inference_edge_mask"
                truth[t, destination] = world_totals[t, destination]
                available[t, destination] = True
            elif count > 0:
                source[t, destination] = "mass_truth_unavailable"

    if np.any(available != np.isfinite(truth)):
        raise AssertionError("Comparable mass truth availability must equal finite comparable truth.")
    return {
        "expected_reporting_mask": expected,
        "truth": truth,
        "available": available,
        "source": source,
        "prediction_mask_type": prediction_mask_type,
        "expected_count": expected_count,
        "observed_expected_count": observed_expected_count,
        "missing_expected_count": missing_expected_count,
    }


def build_artifacts(input_csv: Path = INPUT_CSV, graph_dir: Path = GRAPH_DIR) -> dict[str, object]:
    """Parse B.1 and write auditable truth/state artifacts without imputation."""
    input_csv = Path(input_csv)
    graph_dir = Path(graph_dir)
    if not input_csv.exists():
        raise FileNotFoundError(f"Missing input file: {input_csv}")
    graph_dir.mkdir(parents=True, exist_ok=True)

    print(f"[OECD B.1] Loading {input_csv}...")
    source = pd.read_csv(input_csv, usecols=list(REQUIRED_COLUMNS), low_memory=False)
    b11 = source.loc[source["MEASURE"].eq("B11")].copy()
    if b11.empty:
        raise ValueError("No B11 rows found: expected inflows of foreign population by nationality.")
    b11["REF_AREA"] = _normalise_codes(b11["REF_AREA"])
    b11["CITIZENSHIP"] = _normalise_codes(b11["CITIZENSHIP"])
    b11["TIME_PERIOD"] = pd.to_numeric(b11["TIME_PERIOD"], errors="raise").astype(int)
    b11["value_persons"] = (
        pd.to_numeric(b11["OBS_VALUE"], errors="coerce") * _validate_person_units(b11)
    )
    if (b11["value_persons"].dropna() < 0).any():
        raise ValueError("Negative B.1 values are not silently converted to zero.")

    accepted_country_codes = _load_accepted_country_codes()
    aggregate_audit = _aggregate_code_audit(b11, accepted_country_codes)
    world_rows = b11.loc[b11["CITIZENSHIP"].isin(WORLD_CODES)].copy()
    if world_rows.empty:
        raise ValueError("No B.1 World/Total rows are available; destination mass truth cannot be fabricated.")
    country_pair = (
        b11["REF_AREA"].isin(accepted_country_codes)
        & b11["CITIZENSHIP"].isin(accepted_country_codes)
        & b11["REF_AREA"].ne(b11["CITIZENSHIP"])
    )
    bilateral = b11.loc[country_pair].copy()
    world_rows = world_rows.loc[
        world_rows["REF_AREA"].isin(accepted_country_codes)
    ].copy()
    if bilateral.empty or world_rows.empty:
        raise ValueError("B.1 country-nationality or World-total rows are unavailable after aggregate filtering.")

    bilateral = _deduplicate_exact(
        bilateral, ["REF_AREA", "CITIZENSHIP", "TIME_PERIOD"], "bilateral"
    )
    world_rows = _deduplicate_exact(world_rows, ["REF_AREA", "TIME_PERIOD"], "World-total")
    bilateral_units = set(zip(bilateral["UNIT_MEASURE"].astype(str), bilateral["UNIT_MULT"].astype(str)))
    world_units = set(zip(world_rows["UNIT_MEASURE"].astype(str), world_rows["UNIT_MULT"].astype(str)))
    if bilateral_units != world_units:
        raise ValueError(
            "Bilateral and World totals have different unit metadata: "
            f"bilateral={sorted(bilateral_units)}, world={sorted(world_units)}"
        )

    years = sorted(int(year) for year in b11["TIME_PERIOD"].unique())
    if years != list(range(min(years), max(years) + 1)):
        raise ValueError("B.1 years are not contiguous; temporal alignment is ambiguous.")
    if min(years) != START_YEAR or len(years) != 29 or max(years) != 2023:
        raise ValueError("This implementation preserves the fixed 1995-2023 experiment calendar.")
    year_to_idx = {year: index for index, year in enumerate(years)}
    destinations = sorted(set(bilateral["REF_AREA"]) | set(world_rows["REF_AREA"]))
    nationalities = sorted(set(bilateral["CITIZENSHIP"]))
    node_labels = sorted(set(destinations) | set(nationalities))
    node_to_idx = {label: index for index, label in enumerate(node_labels)}
    T, N = len(years), len(node_labels)

    bilateral_target_flows = np.full((T, N, N), np.nan, dtype=np.float32)
    bilateral_target_observed_mask = np.zeros((T, N, N), dtype=bool)
    for row in bilateral.itertuples(index=False):
        if np.isfinite(row.value_persons):
            t = year_to_idx[row.TIME_PERIOD]
            src = node_to_idx[row.CITIZENSHIP]
            dst = node_to_idx[row.REF_AREA]
            bilateral_target_flows[t, src, dst] = float(row.value_persons)
            bilateral_target_observed_mask[t, src, dst] = True

    world_inflow_totals = np.full((T, N), np.nan, dtype=np.float32)
    for row in world_rows.itertuples(index=False):
        if np.isfinite(row.value_persons):
            world_inflow_totals[year_to_idx[row.TIME_PERIOD], node_to_idx[row.REF_AREA]] = float(row.value_persons)
    world_inflow_available_mask = np.isfinite(world_inflow_totals)

    # Preserve current valid_edge_mask semantics exactly for supervised training.
    legacy_finite = np.where(bilateral_target_observed_mask, bilateral_target_flows, 0.0)
    train_end_idx = year_to_idx[2023 - TEST_WINDOW]
    active_training = legacy_finite[: train_end_idx + 1].sum(axis=0) > 0
    training_destinations = [d for d in destinations if d not in EXCLUDED_TRAINING_DESTINATIONS]
    destination_mask = np.zeros((N, N), dtype=bool)
    destination_mask[:, [node_to_idx[d] for d in training_destinations]] = True
    training_edge_mask = destination_mask & active_training
    np.fill_diagonal(training_edge_mask, False)

    # This is only an enumeration mask. It does not alter observed topology.
    inference_edge_mask = np.zeros((N, N), dtype=bool)
    inference_edge_mask[:, [node_to_idx[d] for d in destinations]] = True
    np.fill_diagonal(inference_edge_mask, False)
    if np.any(np.diag(inference_edge_mask)):
        raise AssertionError("Self-nationality cannot be part of foreign-inflow mass.")
    if any(label not in accepted_country_codes for label in node_labels):
        raise AssertionError("A non-country aggregate escaped the repository ISO node filter.")
    _assert_existing_training_mask(graph_dir, node_labels, training_edge_mask)

    # Backward-compatible finite artifacts remain training-safe only.
    adj_matrices = (legacy_finite * training_edge_mask[None, :, :]).astype(np.float32)
    binary_matrices = (adj_matrices > 0).astype(np.float64)
    comparable = _build_comparable_mass_artifacts(
        years,
        bilateral_target_flows,
        bilateral_target_observed_mask,
        inference_edge_mask,
        world_inflow_totals,
        world_inflow_available_mask,
    )
    excluded_aggregate_present = np.zeros((T, N), dtype=bool)

    excluded_non_world_aggregate = (
        ~b11["CITIZENSHIP"].isin(accepted_country_codes)
        & ~b11["CITIZENSHIP"].isin(WORLD_CODES)
    )

    for row in b11.loc[excluded_non_world_aggregate].itertuples(index=False):
        if row.REF_AREA in node_to_idx and row.TIME_PERIOD in year_to_idx:
            excluded_aggregate_present[
                year_to_idx[row.TIME_PERIOD],
                node_to_idx[row.REF_AREA],
            ] = True
    coverage = _coverage_audit(
        years, destinations, node_to_idx, bilateral_target_flows,
        bilateral_target_observed_mask, inference_edge_mask,
        world_inflow_totals, world_inflow_available_mask,
        comparable["expected_reporting_mask"],
        comparable["truth"],
        comparable["available"],
        comparable["source"],
        comparable["prediction_mask_type"],
        comparable["expected_count"],
        comparable["observed_expected_count"],
        comparable["missing_expected_count"],
        excluded_aggregate_present,
    )
    np.save(graph_dir / "bilateral_target_flows.npy", bilateral_target_flows)
    np.save(graph_dir / "bilateral_target_observed_mask.npy", bilateral_target_observed_mask)
    np.save(graph_dir / "training_edge_mask.npy", training_edge_mask)
    np.save(graph_dir / "inference_edge_mask.npy", inference_edge_mask)
    np.save(graph_dir / "world_inflow_totals.npy", world_inflow_totals)
    np.save(graph_dir / "world_inflow_available_mask.npy", world_inflow_available_mask)
    np.save(
        graph_dir / "expected_bilateral_reporting_mask.npy",
        comparable["expected_reporting_mask"],
    )
    np.save(graph_dir / "comparable_mass_truth.npy", comparable["truth"])
    np.save(
        graph_dir / "comparable_mass_truth_available_mask.npy",
        comparable["available"],
    )
    np.save(graph_dir / "comparable_mass_truth_source.npy", comparable["source"])
    np.save(
        graph_dir / "comparable_mass_prediction_mask_type.npy",
        comparable["prediction_mask_type"],
    )
    np.save(
        graph_dir / "comparable_mass_expected_corridor_count.npy",
        comparable["expected_count"],
    )
    np.save(
        graph_dir / "comparable_mass_observed_expected_corridor_count.npy",
        comparable["observed_expected_count"],
    )
    np.save(
        graph_dir / "comparable_mass_missing_expected_corridor_count.npy",
        comparable["missing_expected_count"],
    )
    np.save(graph_dir / "adj_matrices.npy", adj_matrices)
    np.save(graph_dir / "binary_matrices.npy", binary_matrices)
    np.save(graph_dir / "valid_edge_mask.npy", training_edge_mask)
    np.save(graph_dir / "node_labels.npy", np.asarray(node_labels))
    coverage.to_csv(graph_dir / "target_coverage_audit.csv", index=False)
    aggregate_audit.to_csv(graph_dir / "aggregate_code_audit.csv", index=False)
    (graph_dir / "comparable_mass_source_codebook.json").write_text(
        json.dumps(
            {
                "complete_bilateral_sum": "Observed sum over all current-year legitimate nationality rows after pre-test expected reporting is complete.",
                "world_fallback_incomplete_bilateral": "Raw OECD World/Total metadata when one or more expected rows are missing.",
                "mass_truth_unavailable": "Incomplete expected reporting with no raw OECD World/Total metadata.",
                "mass_truth_unavailable_no_pretest_reporting": "No pre-test bilateral reporting universe exists, so World metadata is retained but not comparable truth.",
                "current_year_observed_country_mask": "Prediction sum uses exactly directly observed legitimate nationality rows in the target year.",
                "inference_edge_mask": "Prediction sum uses all legitimate foreign-nationality inference rows.",
                "pretest_cutoff_year": 2018,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    audit = {
        "source_csv": str(input_csv),
        "raw_columns": list(REQUIRED_COLUMNS),
        "target_semantics": "B11 nationality-destination inflow into reporting destination",
        "unit_metadata": sorted([list(item) for item in bilateral_units]),
        "years": years,
        "node_count": N,
        "reporting_destinations": destinations,
        "training_edge_count": int(training_edge_mask.sum()),
        "inference_edge_count": int(inference_edge_mask.sum()),
        "expected_bilateral_reporting_edge_count": int(comparable["expected_reporting_mask"].sum()),
        "observed_bilateral_cells": int(bilateral_target_observed_mask.sum()),
        "missing_bilateral_cells_in_inference_universe": int(coverage["missing_bilateral_count"].sum()),
        "world_total_available_cells": int(world_inflow_available_mask.sum()),
        "world_total_rows": int(len(world_rows)),
        "excluded_aggregate_code_rows": int(aggregate_audit["row_count"].sum()),
    }
    (graph_dir / "target_artifact_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (graph_dir / "dataset_metadata.txt").write_text(
        "\n".join(
            [
                f"START_YEAR={years[0]}",
                f"END_YEAR={years[-1]}",
                "SOURCE=OECD_B11",
                "TARGET_SEMANTICS=nationality_destination_inflow",
                "WORLD_TOTAL_ROW=CITIZENSHIP=W",
                "UNIT=PS;UNIT_MULT_APPLIED=10**UNIT_MULT",
                "VALID_EDGE_MASK_ALIAS=training_edge_mask.npy",
                "EXPECTED_BILATERAL_REPORTING_MASK=observed_at_least_once_1995_2018",
                "COMPARABLE_MASS_PROTOCOL=complete_bilateral_sum_or_world_fallback",
            ]
        ) + "\n",
        encoding="utf-8",
    )
    return {
        "years": years,
        "node_labels": node_labels,
        "bilateral_target_flows": bilateral_target_flows,
        "observed_mask": bilateral_target_observed_mask,
        "training_edge_mask": training_edge_mask,
        "inference_edge_mask": inference_edge_mask,
        "world_totals": world_inflow_totals,
        "world_total_mask": world_inflow_available_mask,
        "expected_bilateral_reporting_mask": comparable["expected_reporting_mask"],
        "comparable_mass_truth": comparable["truth"],
        "comparable_mass_available": comparable["available"],
        "comparable_mass_source": comparable["source"],
        "comparable_mass_prediction_mask_type": comparable["prediction_mask_type"],
        "coverage": coverage,
        "aggregate_audit": aggregate_audit,
    }


GRAVITY_STATUS_PATH = DATA_DIR.parent / "GRAVITY_ARTIFACT_STATUS.json"
GRAPH_CUTOFFS = tuple(range(START_YEAR, PLAN1_FINAL_CUTOFF + 1))
GRAPH_CORE_FILES = (
    "bilateral_target_flows.npy",
    "bilateral_target_observed_mask.npy",
    "training_edge_mask.npy",
    "inference_edge_mask.npy",
    "world_inflow_totals.npy",
    "world_inflow_available_mask.npy",
    "expected_bilateral_reporting_mask.npy",
    "comparable_mass_truth.npy",
    "comparable_mass_truth_available_mask.npy",
    "comparable_mass_truth_source.npy",
    "comparable_mass_prediction_mask_type.npy",
    "comparable_mass_expected_corridor_count.npy",
    "comparable_mass_observed_expected_corridor_count.npy",
    "comparable_mass_missing_expected_corridor_count.npy",
    "adj_matrices.npy",
    "binary_matrices.npy",
    "valid_edge_mask.npy",
    "node_labels.npy",
    "target_coverage_audit.csv",
    "aggregate_code_audit.csv",
    "comparable_mass_source_codebook.json",
    "target_artifact_audit.json",
    "dataset_metadata.txt",
    "node_universe_manifest.json",
    "inference_universe_manifest.json",
)
GRAVITY_SERVING_SCHEMAS = {
    "gravity_dataset_C_annual.csv": {"iso3", "year"},
    "gravity_culture_religion.csv": {"iso3", "year"},
    "gravity_geo_matrix.csv": {"source_iso", "target_iso", "distance_km", "contiguity"},
    "gravity_resistance_static.csv": {
        "source_iso", "target_iso", "comlang_off", "comlang_ethno", "colony", "dist"
    },
    "gravity_policy_dynamic.csv": {"source_iso", "target_iso", "year", "visa"},
}


def _file_inventory(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }


def _single_version_root(root: Path, name: str) -> Path:
    versions = root.joinpath(name, "versions")
    if versions.is_dir():
        candidates = sorted(path for path in versions.glob("*") if path.is_dir())
    else:
        candidates = sorted(path for path in root.joinpath(name).glob("*") if path.is_dir())
    if len(candidates) != 1:
        raise ArtifactError(
            f"Expected exactly one {name}/versions directory under {root}; "
            f"found {len(candidates)}."
        )
    return candidates[0]


def _expected_graph_files(root: Path) -> set[str]:
    expected = set(GRAPH_CORE_FILES)
    expected.update(
        f"causal_masks_v1/{family}/{prefix}_{year}.npy"
        for family, prefix in (
            ("training", "training_edge_mask"),
            ("reporting", "reporting_expectation_mask"),
        )
        for year in GRAPH_CUTOFFS
    )
    expected.update({"causal_masks_v1/manifest.json", "causal_masks_v1/COMPLETED.json"})

    extract_root = _single_version_root(root, "pretest_b1_identifier_inventory_v1")
    extract_relative = extract_root.relative_to(root).as_posix()
    expected.update(
        f"{extract_relative}/{name}"
        for name in (
            "b1_pretest_through_2018.csv",
            "manifest.json",
            "COMPLETED.json",
            "SCANNER_AUDIT.json",
        )
    )

    source_root = _single_version_root(root, "pretest_mask_sources_v1")
    source_relative = source_root.relative_to(root).as_posix()
    expected.update(
        f"{source_relative}/{name}"
        for name in (
            "bilateral_target_flows_through_2018.npy",
            "bilateral_target_observed_mask_through_2018.npy",
            "inference_edge_mask.npy",
            "node_labels.npy",
            "manifest.json",
            "COMPLETED.json",
        )
    )

    universe_root = _single_version_root(root, "pretest_universes_v1")
    universe_relative = universe_root.relative_to(root).as_posix()
    expected.update(
        f"{universe_relative}/{name}"
        for name in (
            "node_labels.npy",
            "inference_edge_mask.npy",
            "universe_manifest.json",
            "COMPLETED.json",
        )
    )
    return expected


def _validate_graph_contract(graph_dir: Path) -> dict[str, Any]:
    graph_dir = Path(graph_dir).resolve()
    if not graph_dir.is_dir():
        raise ArtifactError(f"Graph_data directory is missing: {graph_dir}")
    if any(path.is_symlink() for path in graph_dir.rglob("*")):
        raise ArtifactError("Graph_data contract must not contain symlinks.")

    actual = _file_inventory(graph_dir)
    expected = _expected_graph_files(graph_dir)
    if actual != expected:
        raise ArtifactError(
            "Graph_data path inventory differs from the complete contract: "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )

    arrays = {
        name: np.load(graph_dir / name, allow_pickle=False)
        for name in GRAPH_CORE_FILES
        if name.endswith(".npy")
    }
    labels = np.asarray(arrays["node_labels.npy"]).astype(str)
    node_count = len(labels)
    tensor_shape = (29, node_count, node_count)
    matrix_shape = (node_count, node_count)
    vector_shape = (29, node_count)
    for name in (
        "bilateral_target_flows.npy",
        "bilateral_target_observed_mask.npy",
        "adj_matrices.npy",
        "binary_matrices.npy",
    ):
        if arrays[name].shape != tensor_shape:
            raise ArtifactError(f"{name} has unexpected shape {arrays[name].shape}.")
    for name in (
        "training_edge_mask.npy",
        "inference_edge_mask.npy",
        "valid_edge_mask.npy",
        "expected_bilateral_reporting_mask.npy",
    ):
        if arrays[name].shape != matrix_shape:
            raise ArtifactError(f"{name} has unexpected shape {arrays[name].shape}.")
    for name in (
        "world_inflow_totals.npy",
        "world_inflow_available_mask.npy",
        "comparable_mass_truth.npy",
        "comparable_mass_truth_available_mask.npy",
        "comparable_mass_truth_source.npy",
        "comparable_mass_prediction_mask_type.npy",
        "comparable_mass_expected_corridor_count.npy",
        "comparable_mass_observed_expected_corridor_count.npy",
        "comparable_mass_missing_expected_corridor_count.npy",
    ):
        if arrays[name].shape != vector_shape:
            raise ArtifactError(f"{name} has unexpected shape {arrays[name].shape}.")
    if labels.shape != (node_count,) or node_count != 221:
        raise ArtifactError(f"Expected 221 graph nodes; found {node_count}.")
    if not np.array_equal(arrays["training_edge_mask.npy"], arrays["valid_edge_mask.npy"]):
        raise ArtifactError("valid_edge_mask.npy is not the approved training-edge alias.")
    if int(arrays["inference_edge_mask.npy"].sum()) != 8360:
        raise ArtifactError("Inference universe does not contain 8,360 corridors.")

    metadata = (graph_dir / "dataset_metadata.txt").read_text(encoding="utf-8")
    if "START_YEAR=1995" not in metadata or "END_YEAR=2023" not in metadata:
        raise ArtifactError("Graph_data calendar is not the approved 1995-2023 calendar.")

    from Scientific_Protocol.pretest_b1 import _validate_frozen_root, derive_pretest_universe

    frozen_root = _single_version_root(graph_dir, "pretest_b1_identifier_inventory_v1")
    _validate_frozen_root(frozen_root)
    universe = derive_pretest_universe(frozen_root, ISO_LOOKUP_CSV)
    if (
        universe["node_count"],
        universe["destination_count"],
        universe["corridor_count"],
    ) != (221, 38, 8360):
        raise ArtifactError("Pretest universe counts differ from 221/38/8360.")

    from Scientific_Protocol.scoped_data import ScopedRepository

    repository = ScopedRepository(graph_dir)
    for cutoff in GRAPH_CUTOFFS:
        repository.load_causal_mask("training", cutoff)
        repository.load_causal_mask("reporting", cutoff)

    return {
        "path": str(graph_dir),
        "file_count": len(actual),
        "node_count": node_count,
        "destination_count": 38,
        "corridor_count": 8360,
        "causal_cutoffs": list(GRAPH_CUTOFFS),
        "scientific_validation": "PASS",
    }


def _compare_graph_science(stage_dir: Path, live_dir: Path) -> dict[str, Any]:
    stage_dir = Path(stage_dir).resolve()
    live_dir = Path(live_dir).resolve()
    stage_files = _file_inventory(stage_dir)
    live_files = _file_inventory(live_dir)
    if stage_files != live_files:
        return {
            "status": "FAIL",
            "inventory_only_stage": sorted(stage_files - live_files),
            "inventory_only_live": sorted(live_files - stage_files),
        }

    array_results: dict[str, bool] = {}
    for relative in sorted(path for path in stage_files if path.endswith(".npy")):
        stage = np.load(stage_dir / relative, allow_pickle=False)
        live = np.load(live_dir / relative, allow_pickle=False)
        if stage.dtype.kind in "fc" and live.dtype.kind in "fc":
            equal = np.array_equal(stage, live, equal_nan=True)
            nan_equal = np.array_equal(np.isnan(stage), np.isnan(live))
        else:
            equal = np.array_equal(stage, live)
            nan_equal = True
        array_results[relative] = bool(
            stage.shape == live.shape
            and stage.dtype == live.dtype
            and nan_equal
            and equal
        )

    stable_results: dict[str, bool] = {}
    for relative in (
        "aggregate_code_audit.csv",
        "target_coverage_audit.csv",
        "dataset_metadata.txt",
        "comparable_mass_source_codebook.json",
    ):
        stable_results[relative] = (stage_dir / relative).read_bytes() == (live_dir / relative).read_bytes()
    status = "PASS" if all(array_results.values()) and all(stable_results.values()) else "FAIL"
    return {
        "status": status,
        "array_count": len(array_results),
        "arrays_exact": all(array_results.values()),
        "array_results": array_results,
        "stable_artifacts_exact": all(stable_results.values()),
        "stable_artifact_results": stable_results,
        "provenance_paths_compared": False,
    }


def _stage_root(value: Path | None, prefix: str) -> Path:
    temporary_root = configured_temporary_root()
    if value is None:
        value = temporary_root / f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    value = Path(value).expanduser().resolve()
    try:
        value.relative_to(temporary_root)
    except ValueError as exc:
        raise ArtifactError(
            f"Temporary build root must be below configured temporary root {temporary_root}: {value}"
        ) from exc
    if value.exists():
        raise ArtifactError(f"Refusing to reuse existing build root: {value}")
    return value


def _build_graph_into(graph_dir: Path) -> dict[str, Any]:
    from Scientific_Protocol.pretest_b1 import materialize_pretest_extract, publish_pretest_universe

    graph_dir = Path(graph_dir).resolve()
    graph_dir.parent.mkdir(parents=True, exist_ok=True)
    artifacts = build_artifacts(input_csv=INPUT_CSV, graph_dir=graph_dir)
    frozen_root = materialize_pretest_extract(
        INPUT_CSV,
        graph_dir / "pretest_b1_identifier_inventory_v1",
    )
    universe = publish_pretest_universe(
        frozen_root,
        ISO_LOOKUP_CSV,
        graph_dir,
    )
    masks = write_causal_masks_from_pretest_extract(
        frozen_root=frozen_root,
        static_metadata=ISO_LOOKUP_CSV,
        graph_dir=graph_dir,
        output_root=graph_dir / "causal_masks_v1",
    )
    return {
        "years": list(artifacts["years"]),
        "node_count": len(artifacts["node_labels"]),
        "training_edge_count": int(artifacts["training_edge_mask"].sum()),
        "inference_edge_count": int(artifacts["inference_edge_mask"].sum()),
        "pretest_counts": {
            "nodes": universe["node_count"],
            "destinations": universe["destination_count"],
            "corridors": universe["corridor_count"],
        },
        "causal_cutoffs": masks["supported_cutoff_years"],
    }


def _replace_live_graph() -> None:
    from Scientific_Protocol.pretest_b1 import materialize_pretest_extract, publish_pretest_universe

    build_artifacts(input_csv=INPUT_CSV, graph_dir=GRAPH_DATA_DIR)
    frozen_root = materialize_pretest_extract(
        INPUT_CSV,
        GRAPH_DATA_DIR / "pretest_b1_identifier_inventory_v1",
    )
    publish_pretest_universe(
        frozen_root,
        ISO_LOOKUP_CSV,
        GRAPH_DATA_DIR,
        regenerate=True,
    )
    write_causal_masks_from_pretest_extract(
        frozen_root=frozen_root,
        static_metadata=ISO_LOOKUP_CSV,
        graph_dir=GRAPH_DATA_DIR,
        output_root=GRAPH_DATA_DIR / "causal_masks_v1",
        regenerate=True,
    )


def build_graph(stage_root: Path | None = None, *, replace_live: bool = False) -> dict[str, Any]:
    """Build and validate Graph_data in private staging before optional publication."""
    stage_root = _stage_root(stage_root, "oecd_graph_build")
    stage_graph = stage_root / "Graph_data"
    staged = _build_graph_into(stage_graph)
    validation = _validate_graph_contract(stage_graph)
    result: dict[str, Any] = {
        "stage_root": str(stage_root),
        "staged_build": staged,
        "staged_validation": validation,
        "live_replacement": "not_requested",
    }
    if GRAPH_DATA_DIR.exists():
        result["live_parity"] = _compare_graph_science(stage_graph, GRAPH_DATA_DIR)
        if result["live_parity"]["status"] != "PASS":
            raise ArtifactError("Staged Graph_data failed scientific parity against the live contract.")
    if replace_live:
        _replace_live_graph()
        live_validation = _validate_graph_contract(GRAPH_DATA_DIR)
        live_parity = _compare_graph_science(stage_graph, GRAPH_DATA_DIR)
        if live_parity["status"] != "PASS":
            raise ArtifactError("Published Graph_data failed parity with its validated stage.")
        result["live_replacement"] = "PUBLISHED_AFTER_STAGED_PARITY"
        result["live_validation"] = live_validation
    return result


def _validate_gravity_serving() -> dict[str, Any]:
    from project_paths import GRAVITY_RAW_DIR, GRAVITY_CSV_DIR

    result: dict[str, Any] = {
        "serving_directory": str(GRAVITY_CSV_DIR),
        "raw_directory": str(GRAVITY_RAW_DIR),
        "processed": {},
        "raw_inventory": {},
    }
    errors: list[str] = []
    for name, required_columns in GRAVITY_SERVING_SCHEMAS.items():
        path = GRAVITY_CSV_DIR / name
        record: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
        if not path.is_file():
            errors.append(f"Missing Gravity serving artifact: {path}")
        else:
            try:
                columns = list(pd.read_csv(path, nrows=0).columns)
                record["columns"] = columns
                record["schema_valid"] = required_columns <= set(columns)
                if not record["schema_valid"]:
                    errors.append(f"Gravity serving schema missing columns in {path}")
            except Exception as exc:
                record["schema_valid"] = False
                record["error"] = str(exc)
                errors.append(f"Cannot read Gravity serving artifact {path}: {exc}")
        result["processed"][name] = record

    raw_files = sorted(path for path in GRAVITY_RAW_DIR.rglob("*") if path.is_file()) if GRAVITY_RAW_DIR.is_dir() else []
    result["raw_inventory"] = {
        "exists": GRAVITY_RAW_DIR.is_dir(),
        "file_count": len(raw_files),
        "files": [str(path.relative_to(GRAVITY_RAW_DIR)) for path in raw_files],
    }
    ucdp = GRAVITY_RAW_DIR / "UCDP" / "organizedviolencecy_v25_1.csv"
    if not ucdp.is_file():
        errors.append(f"Missing UCDP serving input: {ucdp}")
    else:
        columns = set(pd.read_csv(ucdp, nrows=0).columns)
        required = {
            "country_id_cy", "year_cy", "sb_total_deaths_best_cy",
            "ns_total_deaths_best_cy", "os_total_deaths_best_cy",
        }
        if not required <= columns:
            errors.append(f"UCDP serving schema is incomplete: {ucdp}")
    if GRAVITY_STATUS_PATH.is_file():
        try:
            result["generation_capability"] = json.loads(
                GRAVITY_STATUS_PATH.read_text(encoding="utf-8")
            )
        except Exception as exc:
            errors.append(f"Cannot read {GRAVITY_STATUS_PATH}: {exc}")
    else:
        result["generation_capability"] = {
            "status": "not_audited",
            "path": str(GRAVITY_STATUS_PATH),
        }
    result["status"] = "PASS" if not errors else "FAIL"
    result["errors"] = errors
    if errors:
        raise ArtifactError("Gravity serving validation failed: " + "; ".join(errors))
    return result


def validate_repository() -> dict[str, Any]:
    """Read-only validation of raw inputs, Graph_data, and Gravity serving data."""
    if not INPUT_CSV.is_file():
        raise ArtifactError(f"Missing raw OECD input: {INPUT_CSV}")
    source_columns = set(pd.read_csv(INPUT_CSV, nrows=0).columns)
    if set(REQUIRED_COLUMNS) - source_columns:
        raise ArtifactError("Raw OECD input lacks required B.1 columns.")
    if not ISO_LOOKUP_CSV.is_file():
        raise ArtifactError(f"Missing ISO lookup: {ISO_LOOKUP_CSV}")
    lookup_columns = set(pd.read_csv(ISO_LOOKUP_CSV, nrows=0).columns)
    if "Alpha-3 code" not in lookup_columns:
        raise ArtifactError("ISO lookup lacks Alpha-3 code column.")
    return {
        "raw_oecd": {"path": str(INPUT_CSV), "schema_valid": True},
        "iso_lookup": {"path": str(ISO_LOOKUP_CSV), "schema_valid": True},
        "graph": _validate_graph_contract(GRAPH_DATA_DIR),
        "gravity": _validate_gravity_serving(),
        "read_only": True,
    }


def _print_json(value: Mapping[str, Any]) -> None:
    print(methodology_json_dumps(value, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Canonical OECD/Gravity data validation and staged build orchestrator."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate", help="Read-only repository data validation.")
    validate_parser.add_argument("--json", action="store_true", help="Emit machine-readable validation output.")
    graph_parser = subparsers.add_parser("graph", help="Build and validate the complete Graph_data contract.")
    graph_parser.add_argument(
        "--stage-root", type=Path,
        help="Fresh staging root below OECD_MIGRATION_TMP_ROOT, TMPDIR, or the system temp directory.",
    )
    graph_parser.add_argument(
        "--replace-live",
        action="store_true",
        help="After staged parity passes, rerun existing writers against live Graph_data.",
    )
    gravity_parser = subparsers.add_parser(
        "gravity",
        help="Validate versioned Gravity serving artifacts; no remote rebuild is implied.",
    )
    gravity_parser.add_argument("--json", action="store_true", help="Emit machine-readable validation output.")
    all_parser = subparsers.add_parser(
        "all",
        help="Build Graph_data, then validate versioned Gravity serving artifacts.",
    )
    all_parser.add_argument(
        "--stage-root", type=Path,
        help="Fresh staging root below OECD_MIGRATION_TMP_ROOT, TMPDIR, or the system temp directory.",
    )
    all_parser.add_argument(
        "--replace-live",
        action="store_true",
        help="After staged parity passes, rerun existing writers against live Graph_data.",
    )
    args = parser.parse_args(argv)

    try:
        if args.command == "validate":
            result = validate_repository()
            if args.json:
                _print_json(result)
            else:
                print("VALIDATION = PASS")
                print(f"GRAPH_DATA_FILES = {result['graph']['file_count']}")
                gravity_status = result["gravity"]["generation_capability"].get(
                    "status",
                    result["gravity"]["generation_capability"].get("overall_status", "not_audited"),
                )
                print(f"GRAVITY_GENERATION = {gravity_status}")
            return 0
        if args.command == "gravity":
            result = _validate_gravity_serving()
            if args.json:
                _print_json(result)
            else:
                status = result["generation_capability"].get(
                    "status",
                    result["generation_capability"].get("overall_status", "not_audited"),
                )
                print("GRAVITY_SERVING = PASS")
                print(f"GRAVITY_GENERATION = {status}")
            return 0
        if args.command == "graph":
            result = build_graph(args.stage_root, replace_live=args.replace_live)
            _print_json(result)
            return 0
        result = build_graph(args.stage_root, replace_live=args.replace_live)
        result["gravity"] = _validate_gravity_serving()
        result["GRAVITY_GENERATION"] = result["gravity"]["generation_capability"].get(
            "status",
            result["gravity"]["generation_capability"].get("overall_status", "not_audited"),
        )
        _print_json(result)
        return 0
    except (ArtifactError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"build_data: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
