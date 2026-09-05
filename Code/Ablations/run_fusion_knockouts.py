"""HISTORICAL V1 REFERENCE / NON-CANONICAL Fusion knockout CLI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from Comparison.intake import validate_plan3_inputs
from Comparison.paths import ComparisonRunLayout

from .repository_backend import RepositoryKnockoutBackend


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HISTORICAL V1 REFERENCE / NON-CANONICAL Plan-3 controlled Fusion representation knockouts."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "run"):
        command = subparsers.add_parser(name)
        command.add_argument("--plan1-root", type=Path, required=True)
        command.add_argument("--plan1-selection-registry", type=Path)
        command.add_argument("--plan2-weights-root", type=Path, required=True)
        command.add_argument("--plan2-results-root", type=Path, required=True)
        command.add_argument("--plan2-run-id", required=True)
        command.add_argument("--graph-dir", type=Path, required=True)
        command.add_argument("--comparison-weights-root", type=Path, required=True)
        command.add_argument("--comparison-results-root", type=Path, required=True)
        command.add_argument("--comparison-run-id", required=True)
        command.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    intake = validate_plan3_inputs(
        plan1_root=arguments.plan1_root,
        selection_registry_path=arguments.plan1_selection_registry,
        plan2_weights_root=arguments.plan2_weights_root,
        plan2_results_root=arguments.plan2_results_root,
        plan2_run_id=arguments.plan2_run_id,
    )
    layout = ComparisonRunLayout.from_roots(
        weights_root=arguments.comparison_weights_root,
        results_root=arguments.comparison_results_root,
        comparison_run_id=arguments.comparison_run_id,
    )
    backend = RepositoryKnockoutBackend(
        graph_dir=arguments.graph_dir, intake=intake, layout=layout
    )
    result = (
        backend.validate_only(requested_device=arguments.device)
        if arguments.command == "validate"
        else backend.run(requested_device=arguments.device)
    )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
