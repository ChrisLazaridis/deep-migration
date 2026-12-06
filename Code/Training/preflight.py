"""Lightweight data/config preflight without content or source fingerprinting."""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from Scientific_Protocol.methodology_artifacts import ArtifactError
from configs.methodology import ExperimentConfig
from configs.methodology import experiment_config_from_mapping
from Training.methodology_device import resolve_device
from Training.providers import (
    load_source_availability_catalog, required_provider_families_for_rolling,
    validate_provider_payload,
)
from Tuning.families import required_sources_for_family


def _metadata_years(root: Path, time_steps: int) -> tuple[int, ...]:
    start = 1995
    metadata = root / "dataset_metadata.txt"
    if metadata.is_file():
        for line in metadata.read_text(encoding="utf-8").splitlines():
            if line.startswith("START_YEAR="):
                start = int(line.split("=", 1)[1])
                break
    return tuple(range(start, start + int(time_steps)))


def validate_data_config(config: ExperimentConfig) -> dict[str, Any]:
    """Validate the structural data contract without reading target values."""
    config.validate()
    root = config.data_root
    if not root.is_dir():
        raise ArtifactError(f"Configured data root does not exist: {root}")
    missing = [name for name in config.required_data_files if not (root / name).is_file()]
    if missing:
        raise ArtifactError(f"Configured data root lacks required files: {missing}")
    required = {
        "raw": root / "bilateral_target_flows.npy",
        "observed": root / "bilateral_target_observed_mask.npy",
        "legacy": root / "adj_matrices.npy",
        "inference": root / "inference_edge_mask.npy",
        "labels": root / "node_labels.npy",
    }
    absent = [str(path) for path in required.values() if not path.is_file()]
    if absent:
        raise ArtifactError(f"Graph data contract is incomplete: {absent}")
    raw = np.load(required["raw"], mmap_mode="r")
    observed = np.load(required["observed"], mmap_mode="r")
    legacy = np.load(required["legacy"], mmap_mode="r")
    inference = np.load(required["inference"], mmap_mode="r")
    labels = np.asarray(np.load(required["labels"], allow_pickle=True)).astype(str)
    if raw.ndim != 3 or raw.shape[1] != raw.shape[2]:
        raise ArtifactError("Yearly targets must be a [year, source, destination] square tensor.")
    if observed.shape != raw.shape or legacy.shape != raw.shape:
        raise ArtifactError("Target, observation-mask, and fallback-state shapes must agree.")
    if inference.shape != raw.shape[1:]:
        raise ArtifactError("Inference mask must match target source/destination dimensions.")
    if len(labels) != raw.shape[1] or len(set(labels)) != len(labels):
        raise ArtifactError("Node identities must be unique and match tensor node dimensions.")
    # Validate every optional artifact named by the canonical config using
    # mmap headers only.  This checks mask/domain compatibility without
    # loading target values into the preflight process.
    pair_shape = tuple(raw.shape[1:])
    year_node_shape = (int(raw.shape[0]), int(raw.shape[1]))
    structural_shapes = {
        "binary_matrices.npy": tuple(raw.shape),
        "valid_edge_mask.npy": pair_shape,
        "training_edge_mask.npy": pair_shape,
        "expected_bilateral_reporting_mask.npy": pair_shape,
        "world_inflow_totals.npy": year_node_shape,
        "world_inflow_available_mask.npy": year_node_shape,
        "comparable_mass_truth.npy": year_node_shape,
        "comparable_mass_truth_available_mask.npy": year_node_shape,
        "comparable_mass_truth_source.npy": year_node_shape,
        "comparable_mass_prediction_mask_type.npy": year_node_shape,
        "comparable_mass_expected_corridor_count.npy": year_node_shape,
        "comparable_mass_observed_expected_corridor_count.npy": year_node_shape,
        "comparable_mass_missing_expected_corridor_count.npy": year_node_shape,
    }
    for filename, expected_shape in structural_shapes.items():
        path = root / filename
        if not path.is_file():
            continue
        try:
            structural = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise ArtifactError(f"Cannot inspect structural artifact {path}: {exc}") from exc
        if tuple(structural.shape) != tuple(expected_shape):
            raise ArtifactError(
                f"Structural artifact {filename} has shape {tuple(structural.shape)}; "
                f"expected {tuple(expected_shape)}."
            )
    years = _metadata_years(root, raw.shape[0])
    requested = set(config.outer_evaluation_years)
    if not requested <= set(years):
        raise ArtifactError("Configured outer evaluation years are absent from graph-data coverage.")
    if min(config.outer_evaluation_years) - 1 not in set(years):
        raise ArtifactError("Configured outer evaluation has no causal history through its first cutoff.")
    config.output_root.mkdir(parents=True, exist_ok=True)
    if not os.access(config.output_root, os.W_OK):
        raise ArtifactError(f"Configured output root is not writable: {config.output_root}")
    device = resolve_device(config.device)
    return {
        "valid": True,
        "data_root": str(root),
        "output_root": str(config.output_root),
        "years": list(years),
        "target_shape": list(raw.shape),
        "node_count": int(len(labels)),
        "evaluation_years": list(config.outer_evaluation_years),
        "historical_hpo_folds": [fold.__dict__ for fold in config.hpo_folds],
        "device": device,
        "future_target_values_opened": False,
    }


def validate_canonical_preflight(
    config: Mapping[str, Any],
    *,
    data_root: Path,
    output_root: Path,
    units: Any,
    provider: Any | None = None,
    requested_device: str = "cpu",
) -> dict[str, Any]:
    """Validate the rolling configuration, data, selections, and planned units.

    Args:
        config: Rolling experiment settings and effective selections.
        data_root: Directory containing structural graph data.
        output_root: Directory in which the rolling experiment will write results.
        units: Model-year units to verify before fit.
        provider: Optional cutoff provider for validating availability and payloads.
        requested_device: Device passed to the runtime device validator.

    Returns:
        A report describing the validated runtime contract.

    Raises:
        ArtifactError: If any required data, schedule, or selection is invalid.
    """
    # 1. Validate input structure and provider cutoffs without opening truth.
    raw = dict(config)
    if "target_years" not in raw and "outer_evaluation_years" in raw:
        raw["target_years"] = list(raw["outer_evaluation_years"])
    raw["data_root"] = str(Path(data_root))
    raw["output_root"] = str(Path(output_root))
    raw["device"] = str(requested_device)
    experiment = experiment_config_from_mapping(raw)
    data_report = validate_data_config(experiment)

    catalog = tuple(provider.availability_table()) if provider is not None else load_source_availability_catalog()
    catalog_report = {
        "schema_valid": True,
        "source_count": len(catalog),
        "sources": [record.to_dict() for record in catalog],
    }
    enabled = tuple(str(family) for family in raw["enabled_model_families"])
    source_safety: dict[str, str] = {}
    source_classifications: dict[str, dict[str, str]] = {}
    payload_contracts: dict[str, dict[str, Any]] = {}
    if provider is not None and str(raw.get("provider", "oecd")) != "synthetic":
        for family in enabled:
            provider_families = required_provider_families_for_rolling((family,))
            for provider_family in provider_families:
                provider.assert_cutoff_safe(
                    family=provider_family,
                    cutoff_year=max(int(year) - 1 for year in raw["target_years"]),
                )
                payload = validate_provider_payload(
                    provider,
                    family=provider_family,
                    train_cutoff_year=min(int(year) for year in raw["target_years"]) - 1,
                    validation_year=min(int(year) for year in raw["target_years"]),
                    phase="rolling",
                )
                component = payload["components"][provider_family]
                from Tuning.runners import rolling_payload_schema
                schema = rolling_payload_schema(provider_family)
                payload_contracts[provider_family] = {
                    "status": "validated",
                    "required_sources": list(payload["required_sources"]),
                    "required_component_fields": schema["required_component_fields"],
                    "component_fields": sorted(component),
                    "target_truth_opened": bool(
                        getattr(component["scoring"]["truth_gate"], "opened", False)
                    ),
                }
            source_classifications[family] = {
                record.source_name: record.availability_class
                for record in provider.availability_table()
                if any(
                    record.source_name in required_sources_for_family(provider_family)
                    for provider_family in provider_families
                )
            }
            source_safety[family] = "approved_and_present"
    else:
        source_safety = {family: "catalog_checked_fixture_or_deferred" for family in enabled}
        if provider is not None:
            for provider_family in required_provider_families_for_rolling(enabled):
                payload = validate_provider_payload(
                    provider,
                    family=provider_family,
                    train_cutoff_year=min(int(year) for year in raw["target_years"]) - 1,
                    validation_year=min(int(year) for year in raw["target_years"]),
                    phase="rolling",
                )
                component = payload["components"][provider_family]
                from Tuning.runners import rolling_payload_schema
                schema = rolling_payload_schema(provider_family)
                payload_contracts[provider_family] = {
                    "status": "validated",
                    "required_sources": list(payload["required_sources"]),
                    "required_component_fields": schema["required_component_fields"],
                    "component_fields": sorted(component),
                    "target_truth_opened": bool(
                        getattr(component["scoring"]["truth_gate"], "opened", False)
                    ),
                }

    # 2. Check the effective selections that will be passed to model fits.
    selections = raw.get("selected_configurations")
    if not isinstance(selections, Mapping):
        raise ArtifactError("Canonical preflight lacks selected configuration registry.")
    required_selection_keys = {
        "tower_a", "tower_b", "tower_c", "random_forest",
        "minakawa_ggae_gravity", "minakawa_mlp_paper", "minakawa_mlp_rich",
        "fusion:rolling", "fusion:rf_distill",
    }
    if "surge_logistic" in enabled:
        required_selection_keys.add("surge_logistic")
    missing_selections = sorted(required_selection_keys - set(selections))
    if missing_selections:
        raise ArtifactError(f"Canonical preflight selection registry is incomplete: {missing_selections}")
    for key in required_selection_keys:
        record = selections[key]
        if not isinstance(record, Mapping):
            raise ArtifactError(f"Selected configuration {key} is not a mapping.")
        if record.get("completion_status", "selected") not in {"selected", "completed"}:
            raise ArtifactError(f"Selected configuration {key} is incomplete.")
        if not isinstance(record.get("selected_parameters", record.get("parameters")), Mapping):
            raise ArtifactError(f"Selected configuration {key} lacks parameters.")
        # Epoch budgets belong only to models with epoch-based fitting.
        budget = record.get("final_epoch_budget")
        if key in {"random_forest", "surge_logistic"}:
            if budget is not None:
                raise ArtifactError(f"Selected {key} configuration must have null final_epoch_budget.")
        elif budget is None or int(budget) < 1 or int(budget) != budget:
            raise ArtifactError(f"Selected configuration {key} lacks a valid final epoch budget.")

    # 3. Check the roster and summarize the software and data contract.
    roster = tuple(units)
    identities = [
        (unit.model_family, unit.condition, unit.seed, int(unit.target_year))
        for unit in roster
    ]
    if len(identities) != len(set(identities)):
        raise ArtifactError("Canonical preflight model roster contains duplicate units.")
    by_year = Counter(int(unit.target_year) for unit in roster)
    if set(by_year) != {int(year) for year in raw["target_years"]}:
        raise ArtifactError("Canonical preflight roster calendar differs from target-year configuration.")
    if len(set(by_year.values())) != 1:
        raise ArtifactError("Canonical preflight roster is unbalanced across target years.")
    gm = [unit for unit in roster if unit.model_family == "gm_large"]
    if len(gm) != len(raw["target_years"]) or any(
        unit.seed is not None or unit.role != "comparison" for unit in gm
    ):
        raise ArtifactError("Canonical preflight GM-Large roster metadata is invalid.")
    model_roster = {
        "unit_count": len(roster),
        "units_per_target_year": dict(sorted(by_year.items())),
        "gm_large_count": len(gm),
        "roles": Counter(str(unit.role) for unit in roster),
    }
    return {
        "status": "validated",
        "data_contract": data_report,
        "source_catalog": catalog_report,
        "source_safety": source_safety,
        "source_classifications": source_classifications,
        "provider_payload_contracts": payload_contracts,
        "selected_configuration_registry": {
            "required_keys": sorted(required_selection_keys),
            "validated": True,
        },
        "model_roster": model_roster,
        "calendar": {
            "available_years": list(data_report["years"]),
            "target_years": [int(year) for year in raw["target_years"]],
            "hpo_folds": [dict(fold) for fold in raw["hpo_folds"]],
        },
        "target_truth_values_opened": False,
        "fit_started": False,
    }
