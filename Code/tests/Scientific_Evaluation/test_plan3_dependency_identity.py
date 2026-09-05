from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from Evaluation.finalize_results import _parser as finalizer_parser
from Evaluation.run_frozen_backtest import _parser as evaluator_parser
from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.plan3_dependencies import (
    build_plan3_code_dependency_manifest,
    build_production_local_import_closure,
    plan3_component_hash,
)


def _fixture_code_root(tmp_path: Path) -> Path:
    source_root = Path(__file__).resolve().parents[2]
    manifest = build_plan3_code_dependency_manifest(source_root)
    target = tmp_path / "Code"
    for record in manifest["files"]:
        source = source_root / record["path"]
        destination = target / record["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    return target


def test_production_import_closure_is_covered_by_dependency_inventory():
    source_root = Path(__file__).resolve().parents[2]
    closure = build_production_local_import_closure(source_root)
    manifest = build_plan3_code_dependency_manifest(source_root)
    inventory = {record["path"] for record in manifest["files"]}
    assert set(closure["files"]) <= inventory
    assert closure["roots"] == {
        "plan1_hpo": "Tuning.run_hpo",
        "plan1_rf_teacher": "Tuning.generate_rf_teacher_ledger",
        "plan1_fusion_hpo": "Tuning.run_fusion_hpo",
        "plan1_finalization": "Tuning.finalize_plan1",
        "plan2_final_training": "Training.run_final_training",
        "comparison_training": "Comparison.run_comparison_training",
        "knockout_training": "Ablations.run_fusion_knockouts",
        "frozen_inference_and_state": "Evaluation.run_frozen_backtest",
        "aggregation_statistics_and_reporting": "Evaluation.finalize_results",
    }


def test_supported_entry_points_do_not_import_removed_legacy_modules():
    source_root = Path(__file__).resolve().parents[2]
    closure = set(build_production_local_import_closure(source_root)["files"])
    removed = {
        "Train_tower_a.py",
        "Train_tower_b.py",
        "Train_tower_c.py",
        "Train_Fusion_Attention.py",
        "Run_Baselines.py",
        "Feature_Pipeline.py",
        "evaluate_models.py",
        "Ablation_Report.py",
        "Error_Analysis.py",
        "Analyze_Tower_Embedding_Scales.py",
        "Training/run_final_comparison_training.py",
        "Training/final_trainers/with_baselines.py",
        "Models/prob_baselines.py",
    }
    assert closure.isdisjoint(removed)
    assert not any(path.startswith(("Grid_Search/", "Experiments/")) for path in closure)


@pytest.mark.parametrize(
    ("relative", "components"),
    (
        ("Evaluation/run_frozen_backtest.py", {"frozen_inference_and_state"}),
        (
            "Training/final_trainers/towers.py",
            {"comparison_training", "knockout_training"},
        ),
        (
            "Tuning/adapters/fusion.py",
            {"comparison_training", "knockout_training"},
        ),
        ("Tuning/tuners/rf.py", {"comparison_training", "knockout_training"}),
        (
            "Gravity/downloader.py",
            {
                "comparison_training",
                "knockout_training",
                "frozen_inference_and_state",
            },
        ),
        (
            "project_paths.py",
            {
                "comparison_training",
                "knockout_training",
                "frozen_inference_and_state",
            },
        ),
    ),
)
def test_audited_closure_mutations_change_owned_and_combined_hashes(
    tmp_path: Path, relative: str, components: set[str]
):
    root = _fixture_code_root(tmp_path)
    before = build_plan3_code_dependency_manifest(root)
    path = root / relative
    path.write_bytes(path.read_bytes() + b"\n# closure identity mutation\n")
    after = build_plan3_code_dependency_manifest(root)
    assert (
        before["combined_plan3_executable_code_hash"]
        != after["combined_plan3_executable_code_hash"]
    )
    for component in components:
        assert plan3_component_hash(before, component) != plan3_component_hash(
            after, component
        )


@pytest.mark.parametrize(
    ("relative", "components"),
    (
        ("Metrics/core.py", {"metrics_and_comparable_mass", "aggregation_statistics_and_reporting"}),
        ("Temporal_Evaluation.py", {"frozen_inference_and_state", "metrics_and_comparable_mass"}),
        ("Training/final_trainers/fusion.py", {"comparison_training", "knockout_training"}),
        ("Models/minakawa_core.py", {"comparison_training", "frozen_inference_and_state"}),
        ("Models/tower_a.py", {"comparison_training", "knockout_training", "frozen_inference_and_state"}),
        ("Gravity/get.py", {"comparison_training", "knockout_training", "frozen_inference_and_state"}),
        ("Centralities/core.py", {"comparison_training", "knockout_training", "frozen_inference_and_state"}),
        ("Evaluation/metrics.py", {"metrics_and_comparable_mass"}),
        ("Comparison/intake.py", {"comparison_training"}),
        ("Ablations/repository_backend.py", {"knockout_training"}),
    ),
)
def test_load_bearing_byte_change_invalidates_components(
    tmp_path: Path, relative: str, components: set[str]
):
    root = _fixture_code_root(tmp_path)
    before = build_plan3_code_dependency_manifest(root)
    path = root / relative
    path.write_bytes(path.read_bytes() + b"\n# identity mutation\n")
    after = build_plan3_code_dependency_manifest(root)
    assert (
        before["combined_plan3_executable_code_hash"]
        != after["combined_plan3_executable_code_hash"]
    )
    for component in components:
        assert plan3_component_hash(before, component) != plan3_component_hash(
            after, component
        )


@pytest.mark.parametrize(
    "relative",
    ("tests/test_example.py", "Plans/plan.md", "Results/generated.json"),
)
def test_non_executable_change_does_not_change_hash(tmp_path: Path, relative: str):
    root = _fixture_code_root(tmp_path)
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("first", encoding="utf-8")
    before = build_plan3_code_dependency_manifest(root)
    path.write_text("second", encoding="utf-8")
    after = build_plan3_code_dependency_manifest(root)
    assert (
        before["combined_plan3_executable_code_hash"]
        == after["combined_plan3_executable_code_hash"]
    )


@pytest.mark.parametrize("value", ("8", "100", "1000"))
def test_production_clis_reject_bootstrap_override(value: str):
    with pytest.raises(SystemExit):
        evaluator_parser().parse_args(["validate", "--bootstrap-replicates", value])
    with pytest.raises(SystemExit):
        finalizer_parser().parse_args(["--bootstrap-replicates", value])
