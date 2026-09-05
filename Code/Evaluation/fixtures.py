"""Explicitly non-production Plan-3 fixture factories and validators."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_file,
    sha256_json,
)
from Temporal_Evaluation import GraphArtifacts


FIXTURE_SCHEMA = "scientific_plan3_fixture_v1"
FIXTURE_YEARS = (2100, 2101, 2102, 2103)


def fixture_status() -> dict[str, bool]:
    return {
        "test_fixture": True,
        "production_eligible": False,
        "evaluation_eligible": False,
        "outer_test_2019_2023_accessed": False,
    }


def write_fixture_upstream(root: Path | str) -> dict[str, Path]:
    """Create isolated fixture registries; never mimic production eligibility."""
    destination = Path(root).resolve()
    paths = {
        "plan1": destination / "upstream" / "plan1_fixture_registry.json",
        "plan2": destination / "upstream" / "plan2_fixture_registry.json",
        "comparison": destination
        / "upstream"
        / "comparison_fixture_registry.json",
    }
    prior_hash = None
    for name in ("plan1", "plan2", "comparison"):
        path = paths[name]
        payload = {
            "schema_version": FIXTURE_SCHEMA,
            "fixture_kind": name,
            "parent_fixture_registry_hash": prior_hash,
            "years": list(FIXTURE_YEARS),
            "outer_test_2019_2023_accessed": False,
            **fixture_status(),
            "completion_status": "fixture_completed",
        }
        atomic_write_json(path, payload)
        marker = path.with_name(f"{path.stem}.FIXTURE_COMPLETED.json")
        atomic_write_json(
            marker,
            {
                "schema_version": FIXTURE_SCHEMA,
                "registry_sha256": sha256_file(path),
                "completion_status": "fixture_completed",
                **fixture_status(),
            },
        )
        prior_hash = sha256_file(path)
    return paths


def validate_fixture_upstream(paths: Mapping[str, Path | str]) -> dict[str, Any]:
    """Read-only fixture intake; production validators intentionally reject it."""
    expected = ("plan1", "plan2", "comparison")
    if tuple(paths) != expected:
        raise ArtifactError("Fixture upstream inventory/order mismatch.")
    prior_hash = None
    result = {}
    for name in expected:
        path = Path(paths[name]).resolve()
        marker = path.with_name(f"{path.stem}.FIXTURE_COMPLETED.json")
        if not path.is_file() or not marker.is_file():
            raise ArtifactError("Fixture upstream registry/marker is missing.")
        value = json.loads(path.read_text(encoding="utf-8"))
        completion = json.loads(marker.read_text(encoding="utf-8"))
        if (
            value.get("schema_version") != FIXTURE_SCHEMA
            or value.get("test_fixture") is not True
            or value.get("production_eligible") is not False
            or value.get("evaluation_eligible") is not False
            or value.get("outer_test_2019_2023_accessed") is not False
            or value.get("parent_fixture_registry_hash") != prior_hash
            or completion.get("registry_sha256") != sha256_file(path)
            or completion.get("completion_status") != "fixture_completed"
        ):
            raise ArtifactError("Fixture upstream registry identity mismatch.")
        prior_hash = sha256_file(path)
        result[name] = {"path": str(path), "sha256": prior_hash}
    return {
        "schema_version": FIXTURE_SCHEMA,
        "registries": result,
        "intake_validated": True,
        "outer_test_2019_2023_accessed": False,
        **fixture_status(),
    }


def synthetic_graph_artifacts() -> GraphArtifacts:
    """Four-year graph with complete, fallback, excluded, zero, and recursive cases."""
    years = list(FIXTURE_YEARS)
    labels = np.asarray(["AAA", "BBB", "CCC", "DDD"])
    time_count, node_count = len(years), len(labels)
    inference = ~np.eye(node_count, dtype=bool)
    training = inference.copy()
    expected = np.zeros((node_count, node_count), dtype=bool)
    expected[[1, 2, 3], 0] = True
    expected[[0, 2], 1] = True
    expected[[0, 1], 2] = True
    raw = np.full((time_count, node_count, node_count), np.nan, dtype=np.float64)
    observed = np.zeros_like(raw, dtype=bool)
    legacy = np.zeros_like(raw, dtype=np.float64)
    for target_index in range(time_count):
        base = 1.0 + target_index
        for source in range(node_count):
            for destination in range(node_count):
                if source != destination:
                    legacy[target_index, source, destination] = (
                        base + source + destination
                    )
        # Destination AAA: complete bilateral reporting.
        for source in (1, 2, 3):
            observed[target_index, source, 0] = True
            raw[target_index, source, 0] = base + source
        # One directly observed zero in first synthetic evaluation year.
        if target_index == 1:
            raw[target_index, 1, 0] = 0.0
        # Destination BBB: expected AAA row missing, CCC row observed => World fallback.
        observed[target_index, 2, 1] = True
        raw[target_index, 2, 1] = base + 2.0
        # Destination CCC: expected AAA missing, BBB observed, no World => excluded.
        observed[target_index, 1, 2] = True
        raw[target_index, 1, 2] = base + 1.5
        # A diagnostic non-expected row for DDD.
        observed[target_index, 0, 3] = True
        raw[target_index, 0, 3] = base
    world = np.full((time_count, node_count), np.nan, dtype=np.float64)
    world[:, 0] = np.nansum(raw[:, :, 0], axis=1)
    world[:, 1] = 20.0 + np.arange(time_count)
    world_available = np.isfinite(world)
    comparable = np.full_like(world, np.nan)
    comparable_source = np.full(
        world.shape, "mass_truth_unavailable", dtype="<U48"
    )
    mask_type = np.full(world.shape, "excluded", dtype="<U48")
    expected_count = np.broadcast_to(
        expected.sum(axis=0), world.shape
    ).copy().astype(np.int64)
    observed_expected_count = np.zeros_like(expected_count)
    missing_expected_count = np.zeros_like(expected_count)
    for target_index in range(time_count):
        observed_expected_count[target_index] = (
            observed[target_index] & expected
        ).sum(axis=0)
        missing_expected_count[target_index] = (
            expected_count[target_index] - observed_expected_count[target_index]
        )
        for destination in range(node_count):
            if expected_count[target_index, destination] == 0:
                comparable_source[
                    target_index, destination
                ] = "mass_truth_unavailable_no_pretest_reporting"
            elif missing_expected_count[target_index, destination] == 0:
                comparable_source[
                    target_index, destination
                ] = "complete_bilateral_sum"
                mask_type[
                    target_index, destination
                ] = "current_year_observed_country_mask"
                observed_country = (
                    observed[target_index, :, destination]
                    & inference[:, destination]
                )
                comparable[target_index, destination] = raw[
                    target_index, observed_country, destination
                ].sum()
            elif world_available[target_index, destination]:
                comparable_source[
                    target_index, destination
                ] = "world_fallback_incomplete_bilateral"
                mask_type[target_index, destination] = "inference_edge_mask"
                comparable[target_index, destination] = world[
                    target_index, destination
                ]
    artifact = GraphArtifacts(
        graph_dir=Path("/nonproduction/plan3_fixture"),
        node_labels=labels,
        years=years,
        raw_targets=raw,
        observed_mask=observed,
        training_edge_mask=training,
        inference_edge_mask=inference,
        world_totals=world,
        world_available_mask=world_available,
        expected_bilateral_reporting_mask=expected,
        comparable_mass_truth=comparable,
        comparable_mass_truth_available_mask=np.isfinite(comparable),
        comparable_mass_truth_source=comparable_source,
        comparable_mass_prediction_mask_type=mask_type,
        comparable_mass_expected_corridor_count=expected_count,
        comparable_mass_observed_expected_corridor_count=observed_expected_count,
        comparable_mass_missing_expected_corridor_count=missing_expected_count,
        legacy_finite_state=legacy,
    )
    artifact.assert_valid()
    return artifact
