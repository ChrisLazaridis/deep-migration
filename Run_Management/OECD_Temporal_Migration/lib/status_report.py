#!/usr/bin/env python3
"""Read-only scientific-output counters for status.sh."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from Tuning.selection_registry import (
    MANDATORY_SELECTION_KEYS, load_selection_registry, registry_path,
)


parser = argparse.ArgumentParser()
parser.add_argument("--output-root", type=Path, required=True)
args = parser.parse_args()
root = args.output_root
report = {"output_root": str(root)}
registry = registry_path(root)
if registry.is_file():
    try:
        value = load_selection_registry(registry, require_complete=False)
        required = set(value.get("required_selection_keys", []))
        present = set(value.get("selections", {}))
        report["selection_registry"] = {
            "completion_status": value.get("completion_status"),
            "present": len(present),
            "required": len(required),
            "complete": required <= present,
            "mandatory_complete": set(MANDATORY_SELECTION_KEYS) <= present,
        }
    except Exception as exc:
        report["selection_registry"] = {"error": str(exc)}
else:
    report["selection_registry"] = {"present": 0, "complete": False, "mandatory_complete": False}

roster = root / "ROLLING_MODEL_ROSTER.json"
if roster.is_file():
    payload = json.loads(roster.read_text(encoding="utf-8"))
    report["planned_model_year_units"] = len(payload.get("units", []))
else:
    report["planned_model_year_units"] = 0

units = []
for path in root.glob("models/**/unit.json"):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        units.append(str(value.get("status", "unknown")))
    except Exception:
        units.append("corrupt")
report["unit_status_counts"] = dict(sorted(Counter(units).items()))
for name in ("ROLLING_COMPLETION_AUDIT.json", "ROLLING_FINALIZATION.json"):
    report[name] = (root / name).is_file()
print(json.dumps(report, indent=2, sort_keys=True))

