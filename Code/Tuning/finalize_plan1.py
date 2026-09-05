"""Atomically publish the Plan-1 registry only after every producer completes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from Scientific_Protocol.artifacts import ArtifactError, sha256_file, sha256_json
from Scientific_Protocol.manifest import validate_protocol_manifest
from Scientific_Protocol.registry import (
    SELECTED_FAMILIES,
    validate_selected_configuration,
    validate_selection_registry,
    write_selection_registry,
)
from Scientific_Protocol.teacher_ledger import validate_teacher_ledger
from Scientific_Protocol.protocol_paths import store_protocol_artifact


STUDY_DIRECTORY = {
    **{family: family for family in SELECTED_FAMILIES if family != "fusion_shared"},
    "fusion_shared": "fusion",
}


def finalize(*, protocol_root: Path, teacher_ledger_root: Path) -> Path:
    manifest = validate_protocol_manifest(protocol_root / "PROTOCOL_MANIFEST.json")
    configurations = {}
    for family, directory in STUDY_DIRECTORY.items():
        study_root = protocol_root / "studies" / directory
        marker = study_root / "COMPLETED.json"
        study_manifest = study_root / "study_manifest.json"
        selected_path = study_root / "selected_configuration.json"
        if not marker.exists() or not selected_path.exists() or not study_manifest.exists():
            raise ArtifactError(f"Plan-1 family {family} is not complete.")
        completion = json.loads(marker.read_text(encoding="utf-8"))
        if (
            completion.get("study_manifest_sha256") != sha256_file(study_manifest)
            or completion.get("selected_configuration_sha256")
            != sha256_file(selected_path)
        ):
            raise ArtifactError(f"Plan-1 family {family} completion hashes mismatch.")
        value = json.loads(selected_path.read_text(encoding="utf-8"))
        validate_selected_configuration(
            value, family=family, protocol_root=protocol_root
        )
        configurations[family] = value
    rf_config_hash = sha256_json(
        dict(configurations["random_forest"]["selected_parameters"])
    )
    validate_teacher_ledger(
        teacher_ledger_root, selected_rf_config_hash=rf_config_hash
    )
    teacher_path = teacher_ledger_root / "teacher_predictions.parquet"
    destination = protocol_root / "selection" / "selection_registry.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_selection_registry(
        destination,
        configurations,
        teacher_ledger_reference={
            "path": store_protocol_artifact(protocol_root, teacher_path),
            "sha256": sha256_file(teacher_path),
        },
        source_tree_hash=str(manifest["source_tree_hash"]),
        git_commit_or_tree_hash=str(manifest["source_tree_hash"]),
    )
    validate_selection_registry(destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Finalize the complete Plan-1 selection registry."
    )
    parser.add_argument("--protocol-root", type=Path, required=True)
    parser.add_argument("--teacher-ledger-root", type=Path, required=True)
    args = parser.parse_args(argv)
    path = finalize(
        protocol_root=args.protocol_root,
        teacher_ledger_root=args.teacher_ledger_root,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
