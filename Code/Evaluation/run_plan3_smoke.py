"""Bounded CPU fixture smoke spanning intake, training/loading, inference, and registry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_array,
    sha256_file,
    sha256_json,
)

from Comparison.contracts import FINAL_SEEDS, KNOCKOUT_TOWERS
from Comparison.registry import structural_knockout_lineage
from Comparison.io import (
    atomic_joblib_dump,
    atomic_parquet_write,
    joblib_load_checked,
)

from .aggregation import aggregate_seed_metrics
from .comparisons import build_unpaired_comparisons, paired_bootstrap
from .contracts import (
    AdapterCapability,
    ModelDescriptor,
    PredictionOutput,
    PredictionRequest,
    audit_adapter_surface,
)
from .deterministic_baselines import (
    DeterministicBaselineAdapter,
    baseline_descriptor_entries,
    build_baseline_spec,
)
from .fixtures import (
    FIXTURE_SCHEMA,
    FIXTURE_YEARS,
    fixture_status,
    synthetic_graph_artifacts,
    validate_fixture_upstream,
    write_fixture_upstream,
)
from .metrics import calculate_model_results
from .paths import EvaluationRunLayout
from .registry import (
    artifact_record,
    build_evaluation_registry,
    publish_evaluation_registry,
)
from .reporting import generate_plots, generate_tables
from .sequential_engine import run_frozen_model, validate_ledger_parity


class FixtureFrozenAdapter:
    """Load/forward-only bounded adapter; checkpoint is an explicit fixture."""

    def __init__(
        self,
        descriptor: ModelDescriptor,
        capability: AdapterCapability,
        checkpoint: Mapping[str, Any],
    ) -> None:
        self.descriptor = descriptor
        self.capability = capability
        self._kind = str(checkpoint["kind"])
        self._estimator = checkpoint.get("estimator")
        self._intercept = float(checkpoint.get("intercept", 0.0))
        self._slope = float(checkpoint.get("slope", 1.0))
        audit_adapter_surface(self)

    def predict(self, request: PredictionRequest) -> PredictionOutput:
        previous = np.log1p(
            request.state_before[
                request.target_index - 1,
                request.source_indices,
                request.destination_indices,
            ]
        )
        if self._estimator is not None:
            values = self._estimator.predict(previous.reshape(-1, 1))
        else:
            values = self._intercept + self._slope * previous
        return PredictionOutput(
            pred_log=np.clip(np.asarray(values, dtype=np.float64), 0.0, 10.0)
        )


def _entry(
    *,
    family: str,
    condition: str,
    seed: int | None,
    checkpoint_hash: str,
    lineage: str | None = None,
    parent_identity: str | None = None,
) -> dict[str, Any]:
    """Build a synthetic registry entry for a full or reduced model."""
    seed_label = (
        "seed_invariant"
        if family == "gm_large" and condition == "comparison" and seed is None
        else "deterministic" if seed is None else str(int(seed))
    )
    identity = f"{family}:{condition}:{seed_label}"
    selected_condition = (
        parent_identity.split(":")[1]
        if parent_identity is not None
        else condition
    )
    value = {
        "model_identity": identity,
        "artifact_owner": "fixture",
        "family": family,
        "condition": condition,
        "seed": seed,
        "seed_invariant": seed is None,
        "checkpoint_sha256": checkpoint_hash,
        "selected_config_hash": sha256_json(
            {"family": family, "condition": selected_condition}
        ),
        "feature_hash": sha256_json({"fixture_features": True}),
        "pairing_lineage_id": lineage,
        "tower_bundle_hash": lineage,
        "initial_student_state_hash": lineage,
        "sampler_plan_hash": lineage,
        "randomness_plan_hash": lineage,
        "teacher_ledger_hash": (
            lineage if "rf_distill" in condition else None
        ),
        "final_epoch_budget": 1 if family == "fusion" else None,
        **fixture_status(),
    }
    if parent_identity is not None:
        removed = condition.rsplit("_knockout_", 1)[1]
        value.update({
            "parent_model_identity": parent_identity,
            "parent_condition": selected_condition,
            "parent_pairing_lineage_id": lineage,
            "representation_knockout_component": removed,
            "representation_knockout_semantics": "tower_absent_from_model",
            "active_towers": [
                tower for tower in ("tower_a", "tower_b", "tower_c") if tower != removed
            ],
            "pairing_lineage_id": f"{lineage}:{removed}",
            "initial_student_state_hash": checkpoint_hash,
        })
        value["ablation_pairing_lineage_id"] = structural_knockout_lineage(
            {"model_identity": parent_identity, "pairing_lineage_id": lineage}, value,
        )
    return value


def run_smoke(output_root: Path | str) -> dict[str, Any]:
    root = Path(output_root).resolve()
    layout = EvaluationRunLayout.from_root(
        results_root=root, evaluation_run_id="plan3_bounded_fixture"
    )
    upstream = validate_fixture_upstream(write_fixture_upstream(root))
    artifacts = synthetic_graph_artifacts()
    capability = AdapterCapability(
        calendar=tuple(artifacts.years),
        node_labels=tuple(artifacts.node_labels.astype(str)),
        prediction_mask=artifacts.inference_edge_mask.copy(),
        graph_structure_mask=artifacts.training_edge_mask.copy(),
    )
    # Actual bounded training on historical fixture rows.
    historical_state = artifacts.finite_state_template()[0]
    rows, columns = np.where(artifacts.training_edge_mask)
    x_train = np.log1p(historical_state[rows, columns]).reshape(-1, 1)
    y_train = 0.15 + 0.85 * x_train.reshape(-1)
    checkpoint_root = root / "fixture_models"
    descriptors: dict[str, ModelDescriptor] = {}
    checkpoint_paths: dict[str, Path] = {}
    for seed in FINAL_SEEDS:
        estimator = RandomForestRegressor(
            n_estimators=4,
            max_depth=2,
            random_state=seed,
            n_jobs=1,
        ).fit(x_train, y_train)
        path = checkpoint_root / "random_forest" / str(seed) / "model.joblib"
        digest = atomic_joblib_dump(
            path,
            {
                "schema_version": FIXTURE_SCHEMA,
                "kind": "random_forest",
                "estimator": estimator,
                **fixture_status(),
            },
        )
        entry = _entry(
            family="random_forest",
            condition="final",
            seed=seed,
            checkpoint_hash=digest,
        )
        descriptor = ModelDescriptor.from_registry_entry(entry)
        descriptors[descriptor.model_identity] = descriptor
        checkpoint_paths[descriptor.model_identity] = path
    gm = LinearRegression().fit(x_train, y_train)
    gm_path = checkpoint_root / "gm_large" / "deterministic" / "model.joblib"
    gm_hash = atomic_joblib_dump(
        gm_path,
        {
            "schema_version": FIXTURE_SCHEMA,
            "kind": "gm_large",
            "estimator": gm,
            **fixture_status(),
        },
    )
    gm_entry = _entry(
        family="gm_large",
        condition="comparison",
        seed=None,
        checkpoint_hash=gm_hash,
    )
    gm_descriptor = ModelDescriptor.from_registry_entry(gm_entry)
    descriptors[gm_descriptor.model_identity] = gm_descriptor
    checkpoint_paths[gm_descriptor.model_identity] = gm_path
    for parent, slope in (("rolling", 0.82), ("rf_distill", 0.88)):
        lineage = sha256_json({"fixture_fusion_lineage": 101})
        parent_identity = f"fusion:{parent}:101"
        values = (
            [(parent, slope, None)]
            + [
                (f"{parent}_knockout_{tower}", slope - 0.08, parent_identity)
                for tower in KNOCKOUT_TOWERS
            ]
        )
        for condition, condition_slope, parent_reference in values:
            path = checkpoint_root / "fusion" / condition / "101" / "model.joblib"
            digest = atomic_joblib_dump(
                path,
                {
                    "schema_version": FIXTURE_SCHEMA,
                    "kind": "fusion_fixture",
                    "intercept": 0.1,
                    "slope": condition_slope,
                    "representation_knockout_component": (
                        condition.split("_knockout_", 1)[1]
                        if parent_reference else None
                    ),
                    **fixture_status(),
                },
            )
            entry = _entry(
                family="fusion",
                condition=condition,
                seed=101,
                checkpoint_hash=digest,
                lineage=lineage,
                parent_identity=parent_reference,
            )
            descriptor = ModelDescriptor.from_registry_entry(entry)
            descriptors[descriptor.model_identity] = descriptor
            checkpoint_paths[descriptor.model_identity] = path
    baseline_spec = build_baseline_spec(test_fixture=True)
    baseline_entries = baseline_descriptor_entries(baseline_spec)
    for entry in baseline_entries:
        descriptor = ModelDescriptor.from_registry_entry(entry)
        descriptors[descriptor.model_identity] = descriptor
    input_identity = {
        "fixture_upstream": upstream,
        "years": list(FIXTURE_YEARS),
        "deterministic_baseline_specification_hash": baseline_spec[
            "specification_hash"
        ],
        "outer_test_2019_2023_accessed": False,
        **fixture_status(),
    }
    evaluation_identity_hash = sha256_json(input_identity)
    authorization_id = sha256_json(
        {"fixture": True, "evaluation_identity_hash": evaluation_identity_hash}
    )
    fixture_outer_identity = {
        "fixture_target_years": list(FIXTURE_YEARS[1:]),
        "node_labels": list(artifacts.node_labels.astype(str)),
        "raw_targets": sha256_array(artifacts.raw_targets[1:]),
        "observed_mask": sha256_array(artifacts.observed_mask[1:]),
        "training_edge_mask": sha256_array(artifacts.training_edge_mask),
        "inference_edge_mask": sha256_array(artifacts.inference_edge_mask),
        "world_totals": sha256_array(artifacts.world_totals[1:]),
        "comparable_mass_truth": sha256_array(
            artifacts.comparable_mass_truth[1:]
        ),
    }
    outer_test_identity_hash = sha256_json(fixture_outer_identity)
    atomic_write_json(
        layout.outer_test_identity,
        {
            "schema_version": "scientific_outer_test_identity_v1",
            "evaluation_identity_hash": evaluation_identity_hash,
            "test_open_authorization_id": authorization_id,
            "identity": fixture_outer_identity,
            "outer_test_identity_hash": outer_test_identity_hash,
            **fixture_status(),
        },
    )
    outer_test_identity_artifact = {
        **artifact_record(
            layout.outer_test_identity, root=layout.results_root
        ),
        "outer_test_identity_hash": outer_test_identity_hash,
    }
    units = []
    scored_ledgers: dict[str, pd.DataFrame] = {}
    metric_frames: dict[str, dict[str, pd.DataFrame]] = {}
    for descriptor in sorted(
        descriptors.values(), key=lambda value: value.model_identity
    ):
        if descriptor.artifact_kind == "deterministic_rule_spec":
            adapter = DeterministicBaselineAdapter(descriptor, capability)
        else:
            checkpoint = joblib_load_checked(
                checkpoint_paths[descriptor.model_identity],
                descriptor.checkpoint_sha256,
            )
            adapter = FixtureFrozenAdapter(descriptor, capability, checkpoint)
        unit = run_frozen_model(
            artifacts=artifacts,
            adapter=adapter,
            descriptor=descriptor,
            target_years=FIXTURE_YEARS[1:],
            layout=layout,
            evaluation_identity_hash=evaluation_identity_hash,
            outer_test_identity_hash=outer_test_identity_hash,
            test_open_authorization_id=authorization_id,
            inference_code_hash=sha256_json({"fixture_inference": True}),
        )
        units.append(unit)
        scored = pd.read_parquet(layout.scored_ledger(descriptor.slug))
        scored_ledgers[descriptor.model_identity] = scored
        metric_frames[descriptor.model_identity] = calculate_model_results(
            scored, descriptor
        )
    parity = validate_ledger_parity(scored_ledgers)
    primary_identities = [
        *(f"random_forest:final:{seed}" for seed in FINAL_SEEDS),
        "gm_large:comparison:seed_invariant",
        *(f"naive_baseline:{entry['condition']}:deterministic" for entry in baseline_entries),
    ]
    bilateral = pd.concat(
        [metric_frames[identity]["bilateral"] for identity in primary_identities],
        ignore_index=True,
        sort=False,
    )
    world = pd.concat(
        [metric_frames[identity]["world"] for identity in primary_identities],
        ignore_index=True,
        sort=False,
    )
    comparable = pd.concat(
        [metric_frames[identity]["comparable"] for identity in primary_identities],
        ignore_index=True,
        sort=False,
    )
    seed_summary = aggregate_seed_metrics([bilateral, world, comparable])
    metric_paths = {
        "per_seed_metrics": layout.per_seed_metrics,
        "per_seed_world_metrics": layout.per_seed_world_metrics,
        "per_seed_comparable_mass_metrics": layout.per_seed_comparable_metrics,
        "model_seed_summary": layout.seed_summary,
    }
    metric_values = {
        "per_seed_metrics": bilateral,
        "per_seed_world_metrics": world,
        "per_seed_comparable_mass_metrics": comparable,
        "model_seed_summary": seed_summary,
    }
    metric_artifacts = {}
    for name, path in metric_paths.items():
        atomic_parquet_write(path, metric_values[name])
        metric_artifacts[name] = artifact_record(
            path, root=layout.results_root, row_count=len(metric_values[name])
        )
    paired_blocks = []
    bootstrap_blocks = []
    for parent in ("rolling", "rf_distill"):
        left = descriptors[f"fusion:{parent}:101"]
        for tower in KNOCKOUT_TOWERS:
            right = descriptors[f"fusion:{parent}_knockout_{tower}:101"]
            paired, bootstrap = paired_bootstrap(
                left=left,
                right=right,
                left_ledger=scored_ledgers[left.model_identity],
                right_ledger=scored_ledgers[right.model_identity],
                replicate_count=8,
                bootstrap_seed=17,
            )
            paired_blocks.append(paired)
            bootstrap_blocks.append(bootstrap)
    paired_frame = pd.concat(paired_blocks, ignore_index=True)
    bootstrap_frame = pd.concat(bootstrap_blocks, ignore_index=True)
    unpaired = build_unpaired_comparisons(seed_summary)
    atomic_parquet_write(layout.paired_differences, paired_frame)
    atomic_parquet_write(layout.paired_bootstrap, bootstrap_frame)
    atomic_parquet_write(layout.unpaired_comparisons, unpaired)
    comparison_artifacts = {
        "paired_seed_differences": artifact_record(
            layout.paired_differences,
            root=layout.results_root,
            row_count=len(paired_frame),
        ),
        "paired_corridor_bootstrap": artifact_record(
            layout.paired_bootstrap,
            root=layout.results_root,
            row_count=len(bootstrap_frame),
        ),
        "unpaired_between_family": artifact_record(
            layout.unpaired_comparisons,
            root=layout.results_root,
            row_count=len(unpaired),
        ),
    }
    inventory = pd.DataFrame(
        [
            {
                "Model_Identity": descriptor.model_identity,
                "Family": descriptor.family,
                "Condition": descriptor.condition,
                "Seed": descriptor.seed,
                "Seed_Invariant": descriptor.seed_invariant,
            }
            for descriptor in descriptors.values()
        ]
    )
    table_artifacts = generate_tables(
        layout=layout,
        seed_summary=seed_summary,
        per_seed_metrics=bilateral,
        comparable_metrics=comparable,
        paired=paired_frame,
        unpaired=unpaired,
        inventory=inventory,
    )
    plot_artifacts = generate_plots(
        layout=layout,
        seed_summary=seed_summary,
        paired=paired_frame,
    )
    audit = {
        "schema_version": "scientific_final_completion_audit_v1",
        "evaluation_run_id": layout.evaluation_run_id,
        "evaluation_identity_hash": evaluation_identity_hash,
        "test_open_authorization_id": authorization_id,
        "outer_test_identity_hash": outer_test_identity_hash,
        "outer_test_identity_artifact": outer_test_identity_artifact,
        "ledger_parity": parity,
        "observed_zero_preserved": bool(
            any(
                (
                    frame["Target_Observed"].astype(bool)
                    & (frame["True_Flow"] == 0)
                ).any()
                for frame in scored_ledgers.values()
            )
        ),
        "recursive_state_exercised": bool(
            any(
                frame["Used_Recursive_Lag"].astype(bool).any()
                for frame in scored_ledgers.values()
            )
        ),
        "comparable_modes": sorted(
            set(
                pd.concat(scored_ledgers.values())["Mass_Truth_Source"]
                .astype(str)
                .unique()
            )
        ),
        "prediction_materialized_before_truth": True,
        "no_fit_evaluator_assertion": True,
        "metric_artifacts": metric_artifacts,
        "comparison_artifacts": comparison_artifacts,
        "table_artifacts": table_artifacts,
        "plot_artifacts": plot_artifacts,
        "outer_test_2019_2023_accessed": False,
        "status": "fixture_completed",
        **fixture_status(),
    }
    atomic_write_json(layout.final_audit, audit)
    registry = build_evaluation_registry(
        evaluation_run_id=layout.evaluation_run_id,
        evaluation_identity_hash=evaluation_identity_hash,
        input_identity=input_identity,
        outer_test_identity_artifact=outer_test_identity_artifact,
        model_units=units,
        metric_artifacts=metric_artifacts,
        comparison_artifacts=comparison_artifacts,
        table_artifacts=table_artifacts,
        plot_artifacts=plot_artifacts,
        ensemble_artifacts={},
        final_audit={
            **audit,
            "audit_sha256": sha256_file(layout.final_audit),
        },
        production=False,
    )
    published = publish_evaluation_registry(
        layout, registry, production=False
    )
    if layout.final_completion.exists():
        raise ArtifactError("Bounded fixture wrote a production completion marker.")
    return {
        "fixture_registry": published,
        "fixture_registry_path": str(layout.final_registry),
        "fixture_completion_path": str(
            layout.final_registry.parent / "FIXTURE_COMPLETED.json"
        ),
        "production_completion_exists": False,
        "bounded_model_count": len(descriptors),
        "deterministic_baseline_count": len(baseline_entries),
        "synthetic_prediction_years": list(FIXTURE_YEARS[1:]),
        "outer_test_2019_2023_accessed": False,
        "full_comparison_or_ablation_training_launched": False,
        **fixture_status(),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run bounded Plan-3 CPU fixture smoke.")
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    result = run_smoke(arguments.output_root)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
