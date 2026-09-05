"""Versioned executable-code and runtime identity for scientific Plan 3."""
from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

from .artifacts import ArtifactError, sha256_file, sha256_json


PLAN3_CODE_DEPENDENCY_SCHEMA = "scientific_plan3_code_dependency_manifest_v1"
PLAN3_ENVIRONMENT_SCHEMA = "scientific_plan3_environment_identity_v1"

PRODUCTION_IMPORT_ROOTS: Mapping[str, str] = {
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

# Local modules reached through runtime import/loading boundaries. Model modules
# are declared even where a normal import currently also reaches them: replacing
# that import with checkpoint-driven loading must not silently shrink identity.
EXPLICIT_DYNAMIC_DEPENDENCIES: Mapping[str, tuple[str, ...]] = {
    "Comparison.features": ("Gravity.get",),
    "Evaluation.frozen_features": ("Gravity.get", "Centralities.core"),
    "Evaluation.frozen_adapters": (
        "Models.minakawa_core",
        "Models.tower_a",
        "Models.tower_b",
        "Models.tower_c",
        "Models.fusion_parliament",
    ),
    "Scientific_Protocol.model_io": (
        "Models.tower_a",
        "Models.tower_b",
        "Models.tower_c",
        "Models.fusion_parliament",
    ),
}

# Import closure is already restricted to local Python files. These exclusions
# document what is deliberately outside the executable production closure.
IMPORT_CLOSURE_EXCLUSIONS: Mapping[str, str] = {
    "tests/": "test-only code is not imported by production entry points",
    "Plans/": "scientific plans and Markdown are non-executable",
    "generated_outputs/": "generated results are data artifacts, not imports",
    "__pycache__/": "interpreter cache files are not source",
    "Evaluation/run_plan3_smoke.py": "fixture-only smoke entry point",
    "Evaluation/run_plan3_production_equivalent_smoke.py": (
        "fixture-only integrated smoke entry point"
    ),
    "Evaluation/run_plan3_gpu_smoke.py": "fixture-only bounded GPU smoke",
    "Training/run_final_smoke.py": "fixture-only bounded Plan-2 GPU smoke",
}

# Explicit, reviewed inventory.  Some modules are intentionally repeated across
# components: their bytes must invalidate every scientific stage they affect.
COMPONENT_PATTERNS: Mapping[str, tuple[str, ...]] = {
    "plan1_hpo": ("Tuning/run_hpo.py",),
    "plan1_rf_teacher": ("Tuning/generate_rf_teacher_ledger.py",),
    "plan1_fusion_hpo": ("Tuning/run_fusion_hpo.py",),
    "plan1_finalization": ("Tuning/finalize_plan1.py",),
    "plan2_final_training": ("Training/run_final_training.py",),
    "comparison_training": (
        "Comparison/**/*.py",
        "Training/final_trainers/towers.py",
        "Training/final_trainers/fusion.py",
        "Training/run_final_training.py",
        "Training/repository_backend.py",
        "Tuning/adapters/base.py",
        "Tuning/adapters/fusion.py",
        "Tuning/search_spaces.py",
        "Tuning/trajectory.py",
        "Tuning/tuners/rf.py",
        "Models/minakawa_core.py",
        "Models/tower_a.py",
        "Models/tower_b.py",
        "Models/tower_c.py",
        "Models/fusion_parliament.py",
        "Scientific_Protocol/**/*.py",
        "Centralities/core.py",
        "Gravity/get.py",
        "Gravity/downloader.py",
        "Gravity/conflict_loader.py",
        "Gravity/mappings.py",
        "project_paths.py",
    ),
    "knockout_training": (
        "Ablations/**/*.py",
        "Training/final_trainers/fusion.py",
        "Training/final_trainers/towers.py",
        "Training/run_final_training.py",
        "Training/repository_backend.py",
        "Tuning/adapters/base.py",
        "Tuning/adapters/fusion.py",
        "Tuning/search_spaces.py",
        "Tuning/trajectory.py",
        "Tuning/tuners/rf.py",
        "Models/ablation_models.py",
        "Models/tower_a.py",
        "Models/tower_b.py",
        "Models/tower_c.py",
        "Models/fusion_parliament.py",
        "Scientific_Protocol/**/*.py",
        "Centralities/core.py",
        "Gravity/get.py",
        "Gravity/downloader.py",
        "Gravity/conflict_loader.py",
        "Gravity/mappings.py",
        "project_paths.py",
    ),
    "frozen_inference_and_state": (
        "Evaluation/run_frozen_backtest.py",
        "Evaluation/frozen_adapters.py",
        "Evaluation/frozen_features.py",
        "Evaluation/sequential_engine.py",
        "Evaluation/contracts.py",
        "Evaluation/fixtures.py",
        "Temporal_Evaluation.py",
        "Models/minakawa_core.py",
        "Models/ablation_models.py",
        "Models/tower_a.py",
        "Models/tower_b.py",
        "Models/tower_c.py",
        "Models/fusion_parliament.py",
        "Centralities/core.py",
        "Gravity/get.py",
        "Gravity/downloader.py",
        "Gravity/conflict_loader.py",
        "Gravity/mappings.py",
        "project_paths.py",
        "Scientific_Protocol/**/*.py",
    ),
    "metrics_and_comparable_mass": (
        "Metrics/core.py",
        "Evaluation/metrics.py",
        "Evaluation/comparisons.py",
        "Evaluation/sequential_engine.py",
        "Temporal_Evaluation.py",
        "Scientific_Protocol/bootstrap.py",
        "Scientific_Protocol/artifacts.py",
    ),
    "aggregation_statistics_and_reporting": (
        "Evaluation/aggregation.py",
        "Evaluation/comparisons.py",
        "Evaluation/reporting.py",
        "Evaluation/finalize_results.py",
        "Evaluation/registry.py",
        "Metrics/core.py",
        "Scientific_Protocol/bootstrap.py",
        "Scientific_Protocol/artifacts.py",
    ),
    "artifact_and_registry_infrastructure": (
        "Comparison/io.py",
        "Comparison/paths.py",
        "Comparison/registry.py",
        "Evaluation/paths.py",
        "Evaluation/registry.py",
        "Scientific_Protocol/artifacts.py",
        "Scientific_Protocol/checkpoints.py",
        "Scientific_Protocol/final_registry.py",
        "Scientific_Protocol/manifest.py",
        "Scientific_Protocol/model_io.py",
        "Scientific_Protocol/plan3_dependencies.py",
    ),
}

# Imports resolved at runtime or dependencies whose scientific role is broader
# than a static import closure can demonstrate.
DYNAMIC_OR_EXPLICIT = {
    "Centralities/core.py": "dynamic_import",
    "Gravity/get.py": "dynamic_import",
    "Models/minakawa_core.py": "dynamic_checkpoint_model",
    "Models/tower_a.py": "dynamic_checkpoint_model",
    "Models/tower_b.py": "dynamic_checkpoint_model",
    "Models/tower_c.py": "dynamic_checkpoint_model",
    "Models/fusion_parliament.py": "dynamic_checkpoint_model",
    "Metrics/core.py": "explicit_scientific_dependency",
    "Temporal_Evaluation.py": "explicit_scientific_dependency",
    "Training/final_trainers/fusion.py": "explicit_scientific_dependency",
}


def _code_root(root: Path | str | None = None) -> Path:
    value = (
        Path(root).expanduser().resolve()
        if root is not None
        else Path(__file__).resolve().parents[1]
    )
    if not value.is_dir():
        raise ArtifactError(f"Plan-3 Code root does not exist: {value}")
    return value


def _files_for_patterns(code_root: Path, patterns: Iterable[str]) -> set[Path]:
    files: set[Path] = set()
    for pattern in patterns:
        matches = (
            code_root.glob(pattern)
            if any(token in pattern for token in ("*", "?", "["))
            else (code_root / pattern,)
        )
        for path in matches:
            if (
                path.is_file()
                and path.suffix == ".py"
                and "__pycache__" not in path.parts
                and "tests" not in path.parts
            ):
                files.add(path.resolve())
    return files


def _module_index(code_root: Path) -> tuple[dict[str, Path], dict[Path, str]]:
    by_module: dict[str, Path] = {}
    by_path: dict[Path, str] = {}
    for path in code_root.rglob("*.py"):
        if "__pycache__" in path.parts or "tests" in path.parts:
            continue
        relative = path.relative_to(code_root)
        parts = list(relative.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts:
            continue
        module = ".".join(parts)
        resolved = path.resolve()
        by_module[module] = resolved
        by_path[resolved] = module
    return by_module, by_path


def _local_module_paths(module: str, by_module: Mapping[str, Path]) -> set[Path]:
    """Return the module plus every executed local package initializer."""
    parts = module.split(".")
    found: set[Path] = set()
    for end in range(1, len(parts) + 1):
        candidate = ".".join(parts[:end])
        path = by_module.get(candidate)
        if path is not None:
            found.add(path)
    return found


def _resolve_from_module(
    current: str, node: ast.ImportFrom, *, is_package: bool
) -> str:
    if node.level == 0:
        return node.module or ""
    current_path = current.split(".")
    # A package __init__ is indexed as the package itself; other modules use
    # their containing package as the relative-import anchor.
    package = current_path if is_package else current_path[:-1]
    keep = len(package) - (node.level - 1)
    prefix = package[: max(keep, 0)]
    if node.module:
        prefix.extend(node.module.split("."))
    return ".".join(prefix)


def _imports_for_file(
    path: Path,
    *,
    module: str,
    by_module: Mapping[str, Path],
) -> set[Path]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise ArtifactError(f"Cannot audit local imports in {path}: {exc}") from exc
    found: set[Path] = set()
    for node in ast.walk(tree):
        candidates: list[str] = []
        if isinstance(node, ast.Import):
            candidates.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from_module(
                module, node, is_package=path.name == "__init__.py"
            )
            if base:
                candidates.append(base)
            for alias in node.names:
                if alias.name != "*":
                    candidates.append(f"{base}.{alias.name}" if base else alias.name)
        elif isinstance(node, ast.Call) and node.args:
            function_name = ""
            if isinstance(node.func, ast.Name):
                function_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                function_name = node.func.attr
            literal = node.args[0]
            if (
                function_name in {"__import__", "import_module"}
                and isinstance(literal, ast.Constant)
                and isinstance(literal.value, str)
            ):
                candidates.append(literal.value)
        for candidate in candidates:
            found.update(_local_module_paths(candidate, by_module))
    for dynamic in EXPLICIT_DYNAMIC_DEPENDENCIES.get(module, ()):
        found.update(_local_module_paths(dynamic, by_module))
    return found


def build_production_local_import_closure(
    code_root: Path | str | None = None,
) -> dict[str, Any]:
    """Recursively audit repository Python imports from all production roots."""
    root = _code_root(code_root)
    by_module, by_path = _module_index(root)
    component_files: dict[str, list[str]] = {}
    all_files: set[Path] = set()
    for component, root_module in PRODUCTION_IMPORT_ROOTS.items():
        start = by_module.get(root_module)
        if start is None:
            raise ArtifactError(f"Missing Plan-3 production import root: {root_module}")
        pending = [start]
        reached: set[Path] = set()
        while pending:
            path = pending.pop()
            if path in reached:
                continue
            reached.add(path)
            module = by_path[path]
            for dependency in _imports_for_file(
                path, module=module, by_module=by_module
            ):
                if dependency not in reached:
                    pending.append(dependency)
        relative = sorted(path.relative_to(root).as_posix() for path in reached)
        component_files[component] = relative
        all_files.update(reached)
    return {
        "schema_version": "scientific_plan3_local_import_closure_v1",
        "roots": dict(PRODUCTION_IMPORT_ROOTS),
        "components": component_files,
        "files": sorted(path.relative_to(root).as_posix() for path in all_files),
        "dynamic_dependencies": {
            module: list(dependencies)
            for module, dependencies in sorted(EXPLICIT_DYNAMIC_DEPENDENCIES.items())
        },
        "intentional_exclusions": dict(IMPORT_CLOSURE_EXCLUSIONS),
    }


def production_import_component_hash(
    component: str,
    code_root: Path | str | None = None,
) -> str:
    """Hash exactly one authoritative entry point's local import closure."""
    root = _code_root(code_root)
    closure = build_production_local_import_closure(root)
    try:
        files = closure["components"][component]
    except KeyError as exc:
        raise ArtifactError(f"Unknown production import component: {component}") from exc
    return sha256_json(
        [
            {"path": relative, "sha256": sha256_file(root / relative)}
            for relative in files
        ]
    )


def build_plan3_code_dependency_manifest(
    code_root: Path | str | None = None,
) -> dict[str, Any]:
    """Recompute the reviewed component inventories and content hashes."""
    root = _code_root(code_root)
    closure = build_production_local_import_closure(root)
    memberships: dict[str, set[str]] = {}
    component_files: dict[str, list[str]] = {}
    for component, patterns in COMPONENT_PATTERNS.items():
        relative_set = {
            path.relative_to(root).as_posix()
            for path in _files_for_patterns(root, patterns)
        }
        relative_set.update(closure["components"].get(component, ()))
        relative = sorted(relative_set)
        if not relative:
            raise ArtifactError(f"Plan-3 dependency component is empty: {component}")
        component_files[component] = relative
        for path in relative:
            memberships.setdefault(path, set()).add(component)

    records = []
    for relative in sorted(memberships):
        path = root / relative
        records.append(
            {
                "path": relative,
                "sha256": sha256_file(path),
                "components": sorted(memberships[relative]),
                "discovery": DYNAMIC_OR_EXPLICIT.get(relative, "static_import"),
            }
        )
    by_path = {record["path"]: record for record in records}
    component_hashes = {
        component: sha256_json(
            [
                {"path": path, "sha256": by_path[path]["sha256"]}
                for path in paths
            ]
        )
        for component, paths in sorted(component_files.items())
    }
    combined_hash = sha256_json(
        [{"path": record["path"], "sha256": record["sha256"]} for record in records]
    )
    return {
        "schema_version": PLAN3_CODE_DEPENDENCY_SCHEMA,
        "inventory_policy": "production_local_import_closure_plus_reviewed_component_ownership",
        "production_import_closure": closure,
        "closure_file_count": len(closure["files"]),
        "inventory_file_count": len(records),
        "components": {
            name: {"files": files, "sha256": component_hashes[name]}
            for name, files in sorted(component_files.items())
        },
        "files": records,
        "combined_plan3_executable_code_hash": combined_hash,
    }


def plan3_component_hash(
    manifest: Mapping[str, Any], component: str
) -> str:
    try:
        value = manifest["components"][component]["sha256"]
    except (KeyError, TypeError) as exc:
        raise ArtifactError(f"Missing Plan-3 code component: {component}") from exc
    if not isinstance(value, str) or len(value) != 64:
        raise ArtifactError(f"Malformed Plan-3 code component hash: {component}")
    return value


def _module_version(
    import_name: str, distribution_name: str | None = None
) -> str | None:
    try:
        module = importlib.import_module(import_name)
    except (ImportError, OSError):
        module = None
    if module is not None:
        value = getattr(module, "__version__", None)
        if value is not None:
            return str(value)
    try:
        return importlib.metadata.version(distribution_name or import_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_plan3_environment_identity() -> dict[str, Any]:
    """Capture stable runtime versions; excludes timestamps and host ephemera."""
    torch = None
    try:
        torch = importlib.import_module("torch")
    except (ImportError, OSError):
        torch = None
    parquet_engine = None
    for name in ("pyarrow", "fastparquet"):
        version = _module_version(name)
        if version is not None:
            parquet_engine = {"name": name, "version": version}
            break
    payload = {
        "schema_version": PLAN3_ENVIRONMENT_SCHEMA,
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy": _module_version("numpy"),
        "pandas": _module_version("pandas"),
        "scikit_learn": _module_version("sklearn", "scikit-learn"),
        "pytorch": _module_version("torch"),
        "cuda_runtime": (
            None if torch is None else getattr(getattr(torch, "version", None), "cuda", None)
        ),
        "torch_geometric": _module_version("torch_geometric"),
        "libmtl": _module_version("LibMTL", "LibMTL"),
        "joblib": _module_version("joblib"),
        "parquet_engine": parquet_engine,
        "python_abi": getattr(sys.implementation, "cache_tag", None),
    }
    return {**payload, "environment_identity_hash": sha256_json(payload)}


def validate_current_plan3_identity(
    *,
    frozen_manifest: Mapping[str, Any],
    frozen_environment: Mapping[str, Any],
    required_components: Iterable[str],
    code_root: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fail closed when current source bytes or runtime differ from frozen identity."""
    current = build_plan3_code_dependency_manifest(code_root)
    for component in required_components:
        if plan3_component_hash(current, component) != plan3_component_hash(
            frozen_manifest, component
        ):
            raise ArtifactError(
                f"Current Plan-3 {component} code differs from frozen identity."
            )
    environment = build_plan3_environment_identity()
    if (
        environment["environment_identity_hash"]
        != frozen_environment.get("environment_identity_hash")
    ):
        raise ArtifactError("Current Plan-3 runtime environment differs from frozen identity.")
    return current, environment
