from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from Comparison.contracts import (
    FINAL_SEEDS,
    comparison_identities,
    knockout_roster,
    parent_fusion_identities,
    require_exact_final_seeds,
    require_production_artifact,
)
from Comparison.intake import (
    SelectedComparisonConfiguration,
    validate_plan3_inputs,
)
from Comparison.io import (
    atomic_parquet_write,
    publish_unit_manifest,
    relative_to,
    validate_unit_manifest,
)
from Comparison.paths import ComparisonRunLayout
from Comparison.registry import (
    _validate_feature_manifest_file,
    build_final_registry,
    build_stage_registry,
)
from Evaluation.fixtures import (
    fixture_status,
    validate_fixture_upstream,
    write_fixture_upstream,
)
from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_bytes,
    atomic_write_json,
    sha256_json,
)
from Scientific_Protocol.constants import MODEL_INTERFACE_VERSION
from Scientific_Protocol.preprocessing import FittedPreprocessorBundle
from Scientific_Protocol.selection import locked_search_space_for_family
import Comparison.registry as comparison_registry


HASH = "a" * 64


def _selected_record(family: str) -> dict:
    parameters = {}
    for name, specification in locked_search_space_for_family(family).items():
        parameters[name] = (
            specification["values"][0]
            if specification["kind"] == "categorical"
            else specification["low"]
        )
    return {
        "selected_parameters": parameters,
        "selected_artifact_path": f"selection/{family}.json",
        "selected_artifact_sha256": HASH,
        "model_interface_version": MODEL_INTERFACE_VERSION,
        "final_epoch_budget": 2 if family.startswith("minakawa_") else None,
        "production_eligible": True,
        "evaluation_eligible": True,
        "test_fixture": False,
    }


@pytest.mark.parametrize(
    "family",
    (
        "minakawa_ggae_gravity",
        "minakawa_mlp_paper",
        "minakawa_mlp_rich",
        "random_forest",
    ),
)
def test_selected_comparison_configuration_validates_locked_schema(family):
    selected = SelectedComparisonConfiguration.from_record(
        family, _selected_record(family)
    )
    assert selected.family == family
    assert set(selected.parameters) == set(
        locked_search_space_for_family(family)
    )
    assert selected.epoch_budget == (
        2 if family.startswith("minakawa_") else None
    )


def test_selected_configuration_rejects_fixture_and_changed_method():
    fixture = _selected_record("minakawa_mlp_paper")
    fixture["test_fixture"] = True
    fixture["production_eligible"] = False
    with pytest.raises(ArtifactError, match="production selection"):
        SelectedComparisonConfiguration.from_record(
            "minakawa_mlp_paper", fixture
        )
    changed = _selected_record("minakawa_mlp_paper")
    changed["selected_parameters"]["feature_lag"] = 2
    with pytest.raises(ArtifactError, match="locked"):
        SelectedComparisonConfiguration.from_record(
            "minakawa_mlp_paper", changed
        )

def test_stage_registry_boundary_roundtrip_is_self_consistent(monkeypatch):
    comparisons, _, _ = _full_registry_entries()

    boundary = {
        "schema_version": "scientific_comparison_boundary_v1",
        "outer_test_access_assertion": False,
    }
    boundary_hash = sha256_json(boundary)

    registry = build_stage_registry(
        comparison_run_id="run",
        run_identity_hash="2" * 64,
        intake_identity={"input": "frozen"},
        comparison_feature_manifest={
            "path": "manifests/comparison_feature_bundle.json",
            "sha256": "a" * 64,
            "feature_hash": "1" * 64,
        },
        comparison_boundary_payload=boundary,
        comparison_boundary_hash=boundary_hash,
        entries=comparisons,
    )

    assert registry["comparison_boundary_payload"] == boundary
    assert registry["comparison_boundary_hash"] == boundary_hash

    monkeypatch.setattr(
        comparison_registry,
        "validate_registry",
        lambda *args, **kwargs: registry,
    )

    class DummyLayout:
        stage_registry = Path("unused-registry.json")
        stage_completion = Path("unused-completion.json")

    validated = comparison_registry.validate_stage_registry(
        DummyLayout(),
        require_files=False,
    )

    assert validated == registry
def test_fixture_intake_is_explicit_and_production_rejects_it(tmp_path: Path):
    paths = write_fixture_upstream(tmp_path)
    validated = validate_fixture_upstream(paths)
    assert validated["intake_validated"] is True
    assert validated["evaluation_eligible"] is False
    with pytest.raises(ArtifactError, match="production eligible"):
        require_production_artifact(fixture_status(), where="fixture")
    with pytest.raises(ArtifactError):
        validate_plan3_inputs(
            plan1_root=tmp_path / "upstream",
            plan2_weights_root=tmp_path / "fixture-plan2-weights",
            plan2_results_root=tmp_path / "fixture-plan2-results",
            plan2_run_id="fixture",
        )
    missing = dict(paths)
    missing["plan2"] = tmp_path / "absent-plan2-fixture.json"
    with pytest.raises(ArtifactError, match="missing"):
        validate_fixture_upstream(missing)
    atomic_write_json(
        paths["plan2"],
        {
            "schema_version": "scientific_plan3_fixture_v1",
            "tampered": True,
            **fixture_status(),
        },
    )
    with pytest.raises(ArtifactError, match="identity mismatch"):
        validate_fixture_upstream(paths)


def test_exact_seed_inventory_rejects_missing_or_reordered_seed():
    assert require_exact_final_seeds(
        FINAL_SEEDS, where="test"
    ) == FINAL_SEEDS
    with pytest.raises(ArtifactError, match="exact ordered"):
        require_exact_final_seeds(FINAL_SEEDS[:-1], where="test")
    with pytest.raises(ArtifactError, match="exact ordered"):
        require_exact_final_seeds(tuple(reversed(FINAL_SEEDS)), where="test")


def _base_entry(identity, *, owner: str) -> dict:
    budget = (
        None
        if identity.family in {"random_forest", "gm_large"}
        else 2
    )
    return {
        "model_identity": identity.key,
        "artifact_owner": owner,
        "family": identity.family,
        "condition": identity.condition,
        "seed": identity.seed,
        "seed_invariant": identity.seed_invariant,
        "n_runs": 1,
        "checkpoint_path": f"models/{identity.slug}/model.bin",
        "checkpoint_sha256": HASH,
        "manifest_path": f"models/{identity.slug}/manifest.json",
        "manifest_sha256": "b" * 64,
        "training_log_path": f"models/{identity.slug}/training.json",
        "training_log_sha256": "c" * 64,
        "selected_config_hash": "d" * 64,
        "selected_record_hash": "e" * 64,
        "selected_artifact_hash": "f" * 64,
        "final_epoch_budget": budget,
        "feature_hash": "1" * 64,
        "comparison_included": True,
        "ablation_included": False,
        "production_eligible": True,
        "test_fixture": False,
        "run_identity_hash": "2" * 64,
        "completion_status": "completed",
    }


def _full_registry_entries():
    """Build a complete registry fixture with structural knockout lineage."""
    comparisons = [
        _base_entry(identity, owner="plan3")
        for identity in comparison_identities()
    ]
    parents = []
    for identity in parent_fusion_identities():
        entry = _base_entry(identity, owner="plan2")
        lineage = sha256_json({"seed": identity.seed})
        entry.update(
            {
                "selected_config_hash": "3" * 64,
                "feature_hash": "4" * 64,
                "final_epoch_budget": (
                    2 if identity.condition == "rolling" else 3
                ),
                "pairing_lineage_id": lineage,
                "tower_bundle_hash": "5" * 64,
                "initial_student_state_hash": "6" * 64,
                "sampler_plan_hash": "7" * 64,
                "randomness_plan_hash": "8" * 64,
                "teacher_ledger_hash": (
                    "9" * 64
                    if identity.condition == "rf_distill"
                    else None
                ),
            }
        )
        parents.append(entry)
    parent_by_key = {
        (entry["condition"], entry["seed"]): entry for entry in parents
    }
    knockouts = []
    for identity in knockout_roster():
        parent_condition, tower = identity.condition.split(
            "_knockout_", maxsplit=1
        )
        parent = parent_by_key[(parent_condition, identity.seed)]
        entry = _base_entry(identity, owner="plan3")
        for field in (
            "selected_config_hash",
            "final_epoch_budget",
            "feature_hash",
            "pairing_lineage_id",
            "tower_bundle_hash",
            "initial_student_state_hash",
            "sampler_plan_hash",
            "randomness_plan_hash",
            "teacher_ledger_hash",
        ):
            entry[field] = parent[field]
        pairing_lineage_id = sha256_json(
            {
                "parent_pairing_lineage_id": parent["pairing_lineage_id"],
                "parent_model_identity": parent["model_identity"],
                "representation_knockout_component": tower,
                "initial_student_state_hash": parent["initial_student_state_hash"],
            }
        )
        entry.update(
            {
                "ablation_included": True,
                "parent_condition": parent_condition,
                "parent_model_identity": parent["model_identity"],
                "representation_knockout_component": tower,
                "representation_knockout_semantics": "tower_absent_from_model",
                "active_towers": [
                    family for family in ("tower_a", "tower_b", "tower_c")
                    if family != tower
                ],
                "parent_pairing_lineage_id": parent["pairing_lineage_id"],
                "pairing_lineage_id": pairing_lineage_id,
                "ablation_pairing_lineage_id": sha256_json(
                    {
                        "parent_pairing_lineage_id": parent[
                            "pairing_lineage_id"
                        ],
                        "parent_model_identity": parent["model_identity"],
                        "representation_knockout_component": tower,
                        "ablation_pairing_lineage_id": pairing_lineage_id,
                        "initial_student_state_hash": parent[
                            "initial_student_state_hash"
                        ],
                    }
                ),
            }
        )
        knockouts.append(entry)
    return comparisons, parents, knockouts


def test_registry_exact_roster_and_lineage():
    comparisons, parents, knockouts = _full_registry_entries()
    registry = build_final_registry(
        comparison_run_id="run",
        run_identity_hash="2" * 64,
        intake_identity={"input": "frozen"},
        comparison_feature_manifest={
            "path": "manifests/comparison_feature_bundle.json",
            "sha256": "a" * 64,
            "feature_hash": "1" * 64,
        },
        comparison_entries=comparisons,
        parent_entries=parents,
        knockout_entries=knockouts,
    )
    assert len(registry["entries"]) == len(comparisons) + len(parents) + len(knockouts)
    assert registry["representation_knockout_fit_count"] == len(knockouts)
    altered = deepcopy(knockouts)
    altered[0]["sampler_plan_hash"] = "f" * 64
    with pytest.raises(ArtifactError, match="sampler_plan_hash"):
        build_final_registry(
            comparison_run_id="run",
            run_identity_hash="2" * 64,
            intake_identity={"input": "frozen"},
            comparison_feature_manifest={
                "path": "manifests/comparison_feature_bundle.json",
                "sha256": "a" * 64,
                "feature_hash": "1" * 64,
            },
            comparison_entries=comparisons,
            parent_entries=parents,
            knockout_entries=altered,
        )
    with pytest.raises(ArtifactError, match="exact 20 stochastic"):
        build_stage_registry(
            comparison_run_id="run",
            run_identity_hash="2" * 64,
            intake_identity={"input": "frozen"},
            comparison_feature_manifest={
                "path": "manifests/comparison_feature_bundle.json",
                "sha256": "a" * 64,
                "feature_hash": "1" * 64,
            },
            comparison_boundary_payload={
                "schema_version": "scientific_comparison_boundary_v1",
                "outer_test_access_assertion": False,
            },
            comparison_boundary_hash=sha256_json({
                "schema_version": "scientific_comparison_boundary_v1",
                "outer_test_access_assertion": False,
            }),
            entries=comparisons[:-1],
        )


def test_atomic_unit_hash_completion_and_path_confinement(tmp_path: Path):
    checkpoint = tmp_path / "weights" / "model.bin"
    manifest = tmp_path / "results" / "manifest.json"
    atomic_write_bytes(checkpoint, b"checkpoint-v1")
    payload = {
        "schema_version": "unit-v1",
        "completion_status": "completed",
        "run_identity_hash": HASH,
    }
    published = publish_unit_manifest(
        checkpoint_path=checkpoint,
        manifest_path=manifest,
        manifest=payload,
    )
    assert validate_unit_manifest(
        checkpoint_path=checkpoint,
        manifest_path=manifest,
    ) == published
    atomic_write_bytes(checkpoint, b"checkpoint-v2")
    with pytest.raises(ArtifactError, match="hash/completion mismatch"):
        validate_unit_manifest(
            checkpoint_path=checkpoint,
            manifest_path=manifest,
        )
    orphan_checkpoint = tmp_path / "orphan" / "model.bin"
    orphan_manifest = tmp_path / "orphan" / "manifest.json"
    atomic_write_bytes(orphan_checkpoint, b"checkpoint")
    atomic_write_json(
        orphan_manifest,
        {"completion_status": "completed", "checkpoint_sha256": HASH},
    )
    with pytest.raises(ArtifactError, match="requires checkpoint"):
        validate_unit_manifest(
            checkpoint_path=orphan_checkpoint,
            manifest_path=orphan_manifest,
        )
    assert relative_to(
        tmp_path / "results" / "inside.csv",
        tmp_path / "results",
        label="result",
    ) == "inside.csv"
    with pytest.raises(ArtifactError, match="escapes"):
        relative_to(
            tmp_path / "outside.csv",
            tmp_path / "results",
            label="result",
        )
    frame = pd.DataFrame({"Year": [2019, "All"], "Metric": [1.0, 2.0]})
    parquet_path = tmp_path / "results" / "mixed.parquet"
    digest = atomic_parquet_write(parquet_path, frame)
    assert len(digest) == 64
    assert parquet_path.is_file()


def test_serialized_preprocessor_manifest_is_registry_hash_pinned(
    tmp_path: Path,
):
    layout = ComparisonRunLayout.from_roots(
        weights_root=tmp_path / "weights",
        results_root=tmp_path / "results",
        comparison_run_id="run",
    )
    preprocessor = FittedPreprocessorBundle.fit_training_only(
        [[1.0], [2.0]],
        feature_names=["value"],
        fit_years=[2017, 2018],
    )
    payload = {
        "schema_version": "scientific_comparison_feature_bundle_v1",
        "cutoff_year": 2018,
        "feature_hash": "1" * 64,
        "preprocessors": {
            "minakawa_mlp_rich_node": preprocessor.to_dict(),
            "minakawa_mlp_rich_edge": preprocessor.to_dict(),
        },
        "production_eligible": True,
        "evaluation_eligible": True,
        "test_fixture": False,
        "outer_test_accessed": False,
    }
    atomic_write_json(layout.feature_manifest, payload)
    from Scientific_Protocol.artifacts import sha256_file

    record = {
        "path": layout.feature_manifest.relative_to(
            layout.results_root
        ).as_posix(),
        "sha256": sha256_file(layout.feature_manifest),
        "feature_hash": payload["feature_hash"],
    }
    _validate_feature_manifest_file(layout, record)
    payload["feature_hash"] = "2" * 64
    atomic_write_json(layout.feature_manifest, payload)
    with pytest.raises(ArtifactError, match="hash mismatch"):
        _validate_feature_manifest_file(layout, record)
