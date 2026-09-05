"""Stage-local operational runtime compatibility for frozen Plan-3 runs."""
from __future__ import annotations

from typing import Any, Iterable, Mapping

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.plan3_dependencies import (
    build_plan3_code_dependency_manifest,
    build_plan3_environment_identity,
    plan3_component_hash,
)


def _major_minor(value: Any) -> str | None:
    if value is None:
        return None
    parts = str(value).split(".")
    return ".".join(parts[:2])


def environment_compatibility_identity(environment: Mapping[str, Any]) -> dict[str, Any]:
    """Keep serialization/API major-minor versions, discard patch/host metadata."""
    keys = (
        "python",
        "numpy",
        "pandas",
        "scikit_learn",
        "pytorch",
        "cuda_runtime",
        "torch_geometric",
        "libmtl",
        "joblib",
    )
    return {
        "policy": "plan3_major_minor_runtime_compatibility_v1",
        "versions": {key: _major_minor(environment.get(key)) for key in keys},
        "parquet_engine": (
            None
            if environment.get("parquet_engine") is None
            else {
                "name": environment["parquet_engine"].get("name"),
                "version": _major_minor(environment["parquet_engine"].get("version")),
            }
        ),
        "python_abi": environment.get("python_abi"),
    }


def validate_runtime_compatibility(
    *,
    frozen_manifest: Mapping[str, Any],
    frozen_environment: Mapping[str, Any],
    required_components: Iterable[str],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Keep executable bytes strict while allowing documented patch drift."""
    current_code = build_plan3_code_dependency_manifest()
    for component in required_components:
        if plan3_component_hash(current_code, component) != plan3_component_hash(
            frozen_manifest, component
        ):
            raise ArtifactError(f"Current Plan-3 {component} code differs from frozen identity.")
    current_environment = build_plan3_environment_identity()
    expected = environment_compatibility_identity(frozen_environment)
    actual = environment_compatibility_identity(current_environment)
    warnings: list[dict[str, Any]] = []
    for name, expected_version in expected["versions"].items():
        actual_version = actual["versions"].get(name)
        frozen_full = frozen_environment.get(name)
        current_full = current_environment.get(name)
        if frozen_full is not None and current_full is None:
            raise ArtifactError(f"Required runtime library is missing: {name}.")
        if expected_version != actual_version:
            raise ArtifactError(
                f"Runtime major/minor compatibility mismatch for {name}: "
                f"{expected_version!r} != {actual_version!r}."
            )
        if frozen_full != current_full:
            warnings.append(
                {
                    "kind": "allowed_patch_version_drift",
                    "field": name,
                    "frozen": frozen_full,
                    "current": current_full,
                }
            )
    if expected["parquet_engine"] != actual["parquet_engine"]:
        raise ArtifactError("Parquet engine name or major/minor version is incompatible.")
    if frozen_environment.get("python_abi") != current_environment.get("python_abi"):
        raise ArtifactError("Python ABI differs from frozen runtime identity.")
    return current_code, current_environment, warnings
