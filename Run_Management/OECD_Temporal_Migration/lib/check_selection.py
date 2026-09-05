#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from Tuning.selection_registry import load_selection_registry, registry_path


parser = argparse.ArgumentParser()
parser.add_argument("--output-root", type=Path, required=True)
parser.add_argument("--key", action="append", default=[])
parser.add_argument("--complete", action="store_true")
parser.add_argument("--expected-run-id")
args = parser.parse_args()
registry = load_selection_registry(
    registry_path(args.output_root),
    require_complete=args.complete,
    expected_run_id=args.expected_run_id,
)
missing = [key for key in args.key if key not in registry["selections"]]
if missing:
    raise SystemExit(f"selection registry lacks: {missing}")
for key in args.key:
    entry = registry["selections"][key]
    if entry.get("completion_status") not in {"selected", "completed"}:
        raise SystemExit(f"selection registry entry is incomplete: {key}")
print("selection registry check passed")
