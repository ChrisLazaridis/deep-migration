"""Frozen OECD B.1 pretest extraction and universe publication."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .artifacts import ArtifactError, sha256_array, sha256_file, sha256_json

SOURCE_KIND = "pretest_b1_identifier_inventory"
EXTRACT_SCHEMA = "pretest_b1_extract_v1"
UNIVERSE_SCHEMA = "pretest_b1_universe_v1"
MAX_SOURCE_YEAR = 2018
MIN_SOURCE_YEAR = 1995
REQUIRED_COLUMNS = (
    "REF_AREA",
    "CITIZENSHIP",
    "MEASURE",
    "UNIT_MEASURE",
    "UNIT_MULT",
    "TIME_PERIOD",
    "OBS_VALUE",
)
METHODOLOGY = (
    "The node and destination universes were frozen using identifiers present "
    "in the OECD B.1 data through 2018, prior to the fixed 2019-2023 evaluation "
    "period. No identifier availability from the evaluation period was used "
    "to define the prediction universe."
)
LIMITATION = (
    "This is a retrospectively defined pretest benchmark universe rather than "
    "a universal externally fixed country universe."
)
WORLD_CODES = {"W", "TOT", "TOTAL", "_T"}


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _validate_frozen_root(root: Path | str) -> tuple[Path, dict[str, Any]]:
    root = Path(root)
    manifest_path = root / "manifest.json"
    completion_path = root / "COMPLETED.json"
    if not manifest_path.exists() or not completion_path.exists():
        raise ArtifactError("Frozen pretest B.1 extract is incomplete.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != EXTRACT_SCHEMA
        or manifest.get("source_kind") != SOURCE_KIND
        or manifest.get("max_source_year") != MAX_SOURCE_YEAR
        or manifest.get("future_safe") is not True
        or manifest.get("outer_test_years_used") is not False
        or manifest.get("selection_predicate") != "MEASURE == 'B11' and TIME_PERIOD <= 2018"
        or manifest.get("completion_status") != "complete"
    ):
        raise ArtifactError("Frozen pretest B.1 extract policy is invalid.")
    if completion.get("manifest_sha256") != sha256_file(manifest_path):
        raise ArtifactError("Frozen pretest B.1 completion hash mismatch.")
    extract_path = root / str(manifest.get("extract_file", ""))
    if (
        not extract_path.exists()
        or manifest.get("extract_sha256") != sha256_file(extract_path)
        or root.name != manifest.get("extract_sha256")
    ):
        raise ArtifactError("Frozen pretest B.1 extract is not hash-addressed.")
    return extract_path, manifest


def materialize_pretest_extract(
    mixed_source: Path | str, output_root: Path | str
) -> Path:
    """Scan mixed source and publish content-addressed B.1 rows through 2018."""
    mixed_source = Path(mixed_source).resolve()
    output_root = Path(output_root).resolve()
    if not mixed_source.exists():
        raise FileNotFoundError(mixed_source)
    output_root.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=".b1_pretest.", suffix=".csv", dir=output_root
    )
    selected_rows = 0
    selected_years: set[int] = set()
    try:
        with mixed_source.open(newline="", encoding="utf-8-sig") as source, os.fdopen(
            fd, "w", newline="", encoding="utf-8"
        ) as destination:
            reader = csv.DictReader(source)
            if not reader.fieldnames or not set(REQUIRED_COLUMNS) <= set(reader.fieldnames):
                raise ArtifactError("Mixed OECD source lacks required B.1 columns.")
            writer = csv.DictWriter(
                destination, fieldnames=REQUIRED_COLUMNS, lineterminator="\n"
            )
            writer.writeheader()
            for row in reader:
                # Deliberately inspect explicit year first. For post-cutoff rows,
                # no other field participates in selection or validation.
                try:
                    year = int(str(row["TIME_PERIOD"]).strip())
                except (TypeError, ValueError) as exc:
                    raise ArtifactError("OECD row has no explicit integer data year.") from exc
                if year > MAX_SOURCE_YEAR:
                    continue
                if str(row["MEASURE"]).strip() != "B11":
                    continue
                writer.writerow({column: row[column] for column in REQUIRED_COLUMNS})
                selected_rows += 1
                selected_years.add(year)
            destination.flush()
            os.fsync(destination.fileno())
        temporary_path = Path(temporary_name)
        extract_hash = sha256_file(temporary_path)
        version_root = output_root / "versions" / extract_hash
        extract_path = version_root / "b1_pretest_through_2018.csv"
        manifest_path = version_root / "manifest.json"
        completion_path = version_root / "COMPLETED.json"
        if version_root.exists():
            temporary_path.unlink()
            _validate_frozen_root(version_root)
            return version_root
        version_root.mkdir(parents=True)
        os.replace(temporary_path, extract_path)
        manifest = {
            "schema_version": EXTRACT_SCHEMA,
            "source_kind": SOURCE_KIND,
            "selection_predicate": "MEASURE == 'B11' and TIME_PERIOD <= 2018",
            "allowed_source_year_range": [MIN_SOURCE_YEAR, MAX_SOURCE_YEAR],
            "max_source_year": MAX_SOURCE_YEAR,
            "future_safe": True,
            "outer_test_years_used": False,
            "extract_file": extract_path.name,
            "extract_sha256": extract_hash,
            "selected_row_count": selected_rows,
            "selected_years": sorted(selected_years),
            "columns": list(REQUIRED_COLUMNS),
            "post_2018_content_recorded": False,
            "scanner_statement": (
                "The preprocessing scanner physically scanned the mixed unordered "
                "source and selected rows using only the explicit predicate "
                "year <= 2018; post-2018 row content was not materialized."
            ),
            "methodology": METHODOLOGY,
            "limitation": LIMITATION,
            "completion_status": "complete",
        }
        _atomic_json(manifest_path, manifest)
        _atomic_json(
            completion_path,
            {
                "schema_version": EXTRACT_SCHEMA,
                "completion_status": "complete",
                "manifest_sha256": sha256_file(manifest_path),
                "extract_sha256": extract_hash,
            },
        )
        # Scanner audit is not a downstream dependency. It truthfully records
        # the mixed input without making future bytes part of artifact identity.
        _atomic_json(
            version_root / "SCANNER_AUDIT.json",
            {
                "mixed_source_path": str(mixed_source),
                "mixed_source_sha256": sha256_file(mixed_source),
                "scanner_opened_mixed_1995_2023_source": True,
                "selection_predicate": "TIME_PERIOD <= 2018",
                "downstream_dependency": False,
            },
        )
        return version_root
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _accepted_codes(metadata_path: Path) -> set[str]:
    frame = pd.read_csv(metadata_path, usecols=["Alpha-3 code"])
    codes = {
        str(value).strip().upper().replace("XKV", "XKX")
        for value in frame["Alpha-3 code"].dropna()
    }
    if not codes:
        raise ArtifactError("Approved static metadata contains no ISO-3 codes.")
    return codes


def derive_pretest_universe(
    frozen_root: Path | str, static_metadata: Path | str
) -> dict[str, Any]:
    """Derive node/destination/corridor universes from frozen inputs only."""
    extract_path, extract_manifest = _validate_frozen_root(frozen_root)
    metadata_path = Path(static_metadata).resolve()
    accepted = _accepted_codes(metadata_path)
    frame = pd.read_csv(extract_path, usecols=list(REQUIRED_COLUMNS), low_memory=False)
    years = pd.to_numeric(frame["TIME_PERIOD"], errors="raise").astype(int)
    if frame.empty or years.max() != MAX_SOURCE_YEAR or years.min() < MIN_SOURCE_YEAR:
        raise ArtifactError("Frozen pretest B.1 year coverage is invalid.")
    if (years > MAX_SOURCE_YEAR).any() or not frame["MEASURE"].eq("B11").all():
        raise ArtifactError("Frozen extract contains a non-pretest or non-B.1 row.")
    ref = frame["REF_AREA"].astype(str).str.strip().str.upper().replace({"XKV": "XKX"})
    citizenship = (
        frame["CITIZENSHIP"]
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"XKV": "XKX"})
    )
    bilateral = ref.isin(accepted) & citizenship.isin(accepted) & ref.ne(citizenship)
    world_total = ref.isin(accepted) & citizenship.isin(WORLD_CODES)
    bilateral_destinations = set(ref[bilateral])
    world_destinations = set(ref[world_total])
    destinations = tuple(sorted(bilateral_destinations | world_destinations))
    nationalities = tuple(sorted(set(citizenship[bilateral])))
    nodes = tuple(sorted(set(destinations) | set(nationalities)))
    index = {label: position for position, label in enumerate(nodes)}
    mask = np.zeros((len(nodes), len(nodes)), dtype=bool)
    mask[:, [index[label] for label in destinations]] = True
    np.fill_diagonal(mask, False)
    node_order_hash = sha256_json(list(nodes))
    mask_hash = sha256_array(mask)
    provenance = {
        "schema_version": UNIVERSE_SCHEMA,
        "source_kind": SOURCE_KIND,
        "source_paths": {
            "frozen_pretest_extract": str(extract_path.resolve()),
            "approved_static_metadata": str(metadata_path),
        },
        "source_hashes": {
            "frozen_pretest_extract": extract_manifest["extract_sha256"],
            "approved_static_metadata": sha256_file(metadata_path),
        },
        "allowed_source_year_range": [MIN_SOURCE_YEAR, MAX_SOURCE_YEAR],
        "max_source_year": MAX_SOURCE_YEAR,
        "future_safe": True,
        "outer_test_years_used": False,
        "node_labels": list(nodes),
        "destination_labels": list(destinations),
        "destination_provenance": {
            destination: (
                "bilateral_and_world_total"
                if destination in bilateral_destinations
                and destination in world_destinations
                else (
                    "bilateral_only"
                    if destination in bilateral_destinations
                    else "world_total_only"
                )
            )
            for destination in destinations
        },
        "node_count": len(nodes),
        "destination_count": len(destinations),
        "corridor_count": int(mask.sum()),
        "diagonal_policy": "all self corridors excluded",
        "destination_presence_rule": (
            "valid OECD B.1 REF_AREA present through 2018 in either a bilateral "
            "nationality-flow row or a valid World-total reporter row"
        ),
        "world_total_semantics": {
            "establishes_destination_presence_only": True,
            "establishes_bilateral_corridor_activity": False,
            "activates_causal_training_mask": False,
            "activates_causal_reporting_mask": False,
            "world_added_as_node_or_nationality": False,
            "permitted_evaluation_use": (
                "existing destination-level mass/fallback evaluation protocol only"
            ),
        },
        "ordering_logic": "lexicographic ISO-3 after XKV-to-XKX normalization",
        "node_order_hash": node_order_hash,
        "inference_mask_hash": mask_hash,
        "identifiers_included": {
            "nodes": list(nodes),
            "destinations": list(destinations),
        },
        "post_2018_access_proof": {
            "builder_input": str(extract_path.resolve()),
            "builder_opened_mixed_source": False,
            "extract_validation_max_year": int(years.max()),
            "outer_test_rows_present": False,
        },
        "methodology": METHODOLOGY,
        "limitation": LIMITATION,
        "completion_status": "previewed",
    }
    provenance["node_universe_hash"] = sha256_json(
        {
            "labels": list(nodes),
            "source_kind": SOURCE_KIND,
            "source_description": "OECD B.1 identifiers present through 2018",
            "source_path": str(extract_path.resolve()),
            "source_file_sha256": extract_manifest["extract_sha256"],
            "extraction_version": UNIVERSE_SCHEMA,
            "ordering_logic": provenance["ordering_logic"],
            "duplicate_check": "exact_code_uniqueness",
            "node_order_hash": node_order_hash,
            "max_source_year": MAX_SOURCE_YEAR,
            "future_safe": True,
            "outer_test_years_used": False,
        }
    )
    provenance["inference_universe_hash"] = sha256_json(
        {
            "source_kind": SOURCE_KIND,
            "source_file_sha256": extract_manifest["extract_sha256"],
            "static_metadata_sha256": provenance["source_hashes"][
                "approved_static_metadata"
            ],
            "node_order_hash": node_order_hash,
            "mask_sha256": mask_hash,
            "max_source_year": MAX_SOURCE_YEAR,
            "future_safe": True,
            "outer_test_years_used": False,
        }
    )
    provenance["mask"] = mask
    return provenance


def publish_pretest_universe(
    frozen_root: Path | str,
    static_metadata: Path | str,
    graph_dir: Path | str,
    *,
    regenerate: bool = False,
) -> dict[str, Any]:
    """Publish versioned universes after exact production-count preview."""
    result = derive_pretest_universe(frozen_root, static_metadata)
    expected = (221, 38, 8360)
    actual = (
        result["node_count"],
        result["destination_count"],
        result["corridor_count"],
    )
    if actual != expected:
        raise ArtifactError(f"Pretest universe counts {actual} differ from expected {expected}.")
    graph_dir = Path(graph_dir).resolve()
    version_root = (
        graph_dir
        / "pretest_universes_v1"
        / result["source_hashes"]["frozen_pretest_extract"]
    )
    marker = version_root / "COMPLETED.json"
    if marker.exists() and not regenerate:
        raise FileExistsError(
            f"Refusing to overwrite completed pretest universe {version_root}; "
            "use explicit --regenerate."
        )
    version_root.mkdir(parents=True, exist_ok=True)
    labels_path = version_root / "node_labels.npy"
    mask_path = version_root / "inference_edge_mask.npy"
    np.save(labels_path, np.asarray(result["node_labels"]), allow_pickle=False)
    np.save(mask_path, result.pop("mask"), allow_pickle=False)
    result["completion_status"] = "complete"
    result["artifact_paths"] = {
        "node_labels": str(labels_path),
        "inference_mask": str(mask_path),
    }
    result["artifact_hashes"] = {
        "node_labels": sha256_file(labels_path),
        "inference_mask": sha256_file(mask_path),
    }
    universe_path = version_root / "universe_manifest.json"
    _atomic_json(universe_path, result)
    _atomic_json(
        marker,
        {
            "schema_version": UNIVERSE_SCHEMA,
            "completion_status": "complete",
            "universe_manifest_sha256": sha256_file(universe_path),
            "artifact_hashes": result["artifact_hashes"],
        },
    )
    existing_labels = np.load(graph_dir / "node_labels.npy", allow_pickle=False).tolist()
    existing_mask = np.load(
        graph_dir / "inference_edge_mask.npy", allow_pickle=False
    ).astype(bool)
    if existing_labels != result["node_labels"] or sha256_array(existing_mask) != result[
        "inference_mask_hash"
    ]:
        raise ArtifactError("Versioned pretest universe differs from production graph tensors.")
    node_manifest = {
        "schema_version": "node_universe_v1",
        "source_kind": SOURCE_KIND,
        "source_description": "OECD B.1 identifiers present through 2018",
        "provenance_hash": result["node_universe_hash"],
        "source_path": result["source_paths"]["frozen_pretest_extract"],
        "source_file_sha256": result["source_hashes"]["frozen_pretest_extract"],
        "extraction_version": UNIVERSE_SCHEMA,
        "ordering_logic": result["ordering_logic"],
        "duplicate_check": "exact_code_uniqueness",
        "node_order_hash": result["node_order_hash"],
        "labels": result["node_labels"],
        "max_source_year": MAX_SOURCE_YEAR,
        "future_safe": True,
        "outer_test_years_used": False,
        "versioned_universe_manifest": str(universe_path),
    }
    inference_manifest = {
        "schema_version": "inference_universe_v1",
        "source_kind": SOURCE_KIND,
        "source_path": result["source_paths"]["frozen_pretest_extract"],
        "source_file_sha256": result["source_hashes"]["frozen_pretest_extract"],
        "static_metadata_path": result["source_paths"]["approved_static_metadata"],
        "static_metadata_sha256": result["source_hashes"]["approved_static_metadata"],
        "node_order_hash": result["node_order_hash"],
        "mask_sha256": result["inference_mask_hash"],
        "inference_universe_hash": result["inference_universe_hash"],
        "max_source_year": MAX_SOURCE_YEAR,
        "future_safe": True,
        "outer_test_years_used": False,
        "destination_labels": result["destination_labels"],
        "destination_provenance": result["destination_provenance"],
        "destination_count": result["destination_count"],
        "corridor_count": result["corridor_count"],
        "diagonal_policy": result["diagonal_policy"],
        "destination_presence_rule": result["destination_presence_rule"],
        "world_total_semantics": result["world_total_semantics"],
        "versioned_mask_path": str(mask_path),
        "completion_status": "complete",
    }
    _atomic_json(graph_dir / "node_universe_manifest.json", node_manifest)
    _atomic_json(graph_dir / "inference_universe_manifest.json", inference_manifest)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract = subparsers.add_parser("extract")
    extract.add_argument("--mixed-source", type=Path, required=True)
    extract.add_argument("--output-root", type=Path, required=True)
    universe = subparsers.add_parser("universe")
    universe.add_argument("--frozen-root", type=Path, required=True)
    universe.add_argument("--static-metadata", type=Path, required=True)
    universe.add_argument("--graph-dir", type=Path, required=True)
    universe.add_argument("--preview", action="store_true")
    universe.add_argument("--regenerate", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "extract":
        root = materialize_pretest_extract(args.mixed_source, args.output_root)
        print(root)
        return 0
    result = derive_pretest_universe(args.frozen_root, args.static_metadata)
    printable = {key: value for key, value in result.items() if key != "mask"}
    print(json.dumps(printable, indent=2, sort_keys=True))
    if not args.preview:
        publish_pretest_universe(
            args.frozen_root,
            args.static_metadata,
            args.graph_dir,
            regenerate=args.regenerate,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
