#!/usr/bin/env python3
"""Read-only structural and scientific-gate preflight for the operator shell."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from Scientific_Protocol.methodology_artifacts import ArtifactError, read_json_object
from Training.providers import (
    OECDCutoffProvider, SyntheticCutoffProvider,
    required_provider_families_for_rolling, validate_provider_payload,
)
from Tuning.canonical_hpo import configured_experiment_config
from Tuning.families import HPO_FAMILIES, required_sources_for_family
from Tuning.selection_registry import registry_path, resolve_experiment_selections


def _years(root: Path, count: int) -> list[int]:
    start = 1995
    metadata = root / "dataset_metadata.txt"
    if metadata.is_file():
        for line in metadata.read_text(encoding="utf-8").splitlines():
            if line.startswith("START_YEAR="):
                start = int(line.split("=", 1)[1])
                break
    return list(range(start, start + int(count)))


def _check_graph(root: Path, config: Any) -> dict[str, Any]:
    required = {
        "bilateral_target_flows.npy": root / "bilateral_target_flows.npy",
        "bilateral_target_observed_mask.npy": root / "bilateral_target_observed_mask.npy",
        "adj_matrices.npy": root / "adj_matrices.npy",
        "inference_edge_mask.npy": root / "inference_edge_mask.npy",
        "node_labels.npy": root / "node_labels.npy",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise ArtifactError(f"missing graph-data files: {missing}")
    raw = np.load(required["bilateral_target_flows.npy"], mmap_mode="r")
    observed = np.load(required["bilateral_target_observed_mask.npy"], mmap_mode="r")
    legacy = np.load(required["adj_matrices.npy"], mmap_mode="r")
    inference = np.load(required["inference_edge_mask.npy"], mmap_mode="r")
    labels = np.asarray(np.load(required["node_labels.npy"], allow_pickle=True)).astype(str)
    if raw.ndim != 3 or raw.shape[1] != raw.shape[2]:
        raise ArtifactError(f"target tensor is not square 3-D: {raw.shape}")
    if observed.shape != raw.shape or legacy.shape != raw.shape or inference.shape != raw.shape[1:]:
        raise ArtifactError("graph-data mask/state dimensions disagree")
    if len(labels) != raw.shape[1] or len(set(labels)) != len(labels):
        raise ArtifactError("node labels are not unique or do not match graph dimensions")
    years = _years(root, raw.shape[0])
    target_years = tuple(int(value) for value in config.outer_evaluation_years)
    if not set(target_years) <= set(years) or min(target_years) - 1 not in years:
        raise ArtifactError(f"configured target years lack causal graph coverage: {target_years}")
    return {"years": years, "target_years": list(target_years), "target_shape": list(raw.shape), "node_count": len(labels)}


def _families(stage: str, config: Any) -> tuple[str, ...]:
    if stage == "hpo":
        return tuple(HPO_FAMILIES)
    return tuple(dict.fromkeys(str(value) for value in config.enabled_model_families))


def main() -> int:
    """Print the managed preflight report and return its shell exit status."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("hpo", "training", "evaluation"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    report: dict[str, Any] = {"stage": args.stage, "checks": {}, "source_gates": {}}
    try:
        # 1. Validate the runtime configuration and all cutoff-safe inputs.
        config = configured_experiment_config(args.config)
        config.validate()
        report["checks"]["config"] = "ok"
        report["checks"]["graph_data"] = _check_graph(args.data_root, config)
        if args.output_root.exists():
            writable = os.access(args.output_root, os.W_OK)
        else:
            writable = args.output_root.parent.is_dir() and os.access(args.output_root.parent, os.W_OK)
        if not writable:
            raise ArtifactError(f"output root is not writable: {args.output_root}")
        report["checks"]["output_root"] = {"path": str(args.output_root), "writable": True}

        raw_config = read_json_object(args.config, label="runtime configuration")
        provider_kind = str(raw_config.get("provider", "oecd"))
        if provider_kind not in {"oecd", "synthetic"}:
            raise ArtifactError(f"Unsupported runtime provider: {provider_kind!r}")
        provider = (
            SyntheticCutoffProvider()
            if provider_kind == "synthetic"
            else OECDCutoffProvider(args.data_root)
        )
        cutoff = min(int(year) for year in config.outer_evaluation_years) - 1
        for family in _families(args.stage, config):
            try:
                provider_families = required_provider_families_for_rolling((family,))
                for provider_family in provider_families:
                    provider.assert_cutoff_safe(family=provider_family, cutoff_year=cutoff)
                    if provider_kind == "oecd":
                        provider._assert_approved_source_files_present(provider_family)
                required = {
                    source
                    for provider_family in provider_families
                    for source in required_sources_for_family(provider_family)
                }
                report["source_gates"][family] = {
                    "status": "approved_and_present",
                    "classifications": {
                        record.source_name: record.availability_class
                        for record in provider.availability_table()
                        if record.source_name in required
                    },
                }
                for provider_family in provider_families:
                    payload = validate_provider_payload(
                        provider,
                        family=provider_family,
                        train_cutoff_year=cutoff,
                        validation_year=cutoff + 1,
                        phase="rolling",
                    )
                    component = payload["components"][provider_family]
                    from Tuning.runners import rolling_payload_schema
                    schema = rolling_payload_schema(provider_family)
                    report.setdefault("payload_contracts", {})[provider_family] = {
                        "status": "validated",
                        "required_sources": list(payload["required_sources"]),
                        "required_component_fields": schema["required_component_fields"],
                        "component_fields": sorted(component),
                        "target_truth_opened": bool(
                            getattr(component["scoring"]["truth_gate"], "opened", False)
                        ),
                    }
            except Exception as exc:  # report every gate; fail closed below
                report["source_gates"][family] = {"blocked": str(exc)}

        # 2. Require benchmark HPO and resolve the neural settings for training.
        if args.stage in {"training", "evaluation"}:
            registry = resolve_experiment_selections(
                registry_path(args.output_root),
                expected_run_id=config.run_id,
            )
            report["checks"]["selection_registry"] = {
                "comparison_hpo": "complete",
                "neural_selection_source": registry["effective_selection"]["neural_selection_source"],
            }
        else:
            report["checks"]["selection_registry"] = "not_required_before_hpo_completion"

        # 3. Check that the selected backend exposes the allocated CUDA device.
        if str(args.device).startswith("cuda:"):
            import torch

            report["checks"]["gpu"] = {
                "cuda_available": bool(torch.cuda.is_available()),
                "device_count": int(torch.cuda.device_count()),
            }
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise ArtifactError("GPU preflight did not observe exactly one masked CUDA device")
        else:
            report["checks"]["gpu"] = "not_requested"
    except Exception as exc:
        report["error"] = str(exc)

    blocked = bool(report.get("error")) or any(
        isinstance(value, dict) and "blocked" in value
        for value in (
            *report["source_gates"].values(),
            *report.get("payload_contracts", {}).values(),
        )
    )
    report["status"] = "blocked" if blocked else "validated"
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
