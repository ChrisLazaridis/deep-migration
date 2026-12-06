#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from Tuning.selection_registry import (
    load_selection_registry, registry_path, resolve_experiment_selections,
)


parser = argparse.ArgumentParser()
parser.add_argument("--output-root", type=Path, required=True)
parser.add_argument("--key", action="append", default=[])
scope = parser.add_mutually_exclusive_group()
scope.add_argument("--complete", action="store_true")
scope.add_argument("--mandatory", action="store_true")
parser.add_argument("--expected-run-id")
args = parser.parse_args()
path = registry_path(args.output_root)
if args.complete or args.mandatory:
    registry = resolve_experiment_selections(
        path, expected_run_id=args.expected_run_id, require_neural=args.complete,
    )
else:
    registry = load_selection_registry(path, expected_run_id=args.expected_run_id)
missing = [key for key in args.key if key not in registry["selections"]]
if missing:
    raise SystemExit(f"selection registry lacks: {missing}")
for key in args.key:
    entry = registry["selections"][key]
    if entry.get("completion_status") not in {"selected", "completed"}:
        raise SystemExit(f"selection registry entry is incomplete: {key}")
print("selection registry check passed")
