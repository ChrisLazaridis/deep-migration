"""Byte-identical Fusion initialization and randomness lineage."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .artifacts import ArtifactError, sha256_array, sha256_bytes, sha256_json


def _state_payload(state: Mapping[str, Any]) -> bytes:
    chunks: list[bytes] = []
    for name in sorted(state):
        value = state[name]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        array = np.ascontiguousarray(np.asarray(value))
        chunks.append(name.encode("utf-8") + b"\0" + str(array.dtype).encode() + b"\0" + repr(array.shape).encode() + b"\0" + array.tobytes())
    return b"".join(chunks)


def initial_student_state_hash(state: Mapping[str, Any]) -> str:
    return sha256_bytes(_state_payload(state))


def sampler_plan_hash(plan: Any) -> str:
    if isinstance(plan, bytes):
        return sha256_bytes(plan)
    return sha256_json(plan)


@dataclass(frozen=True)
class PairingLineage:
    pairing_lineage_id: str
    initial_student_state_hash: str
    tower_bundle_hash: str
    sampler_plan_hash: str
    seed: int

    @classmethod
    def create(cls, *, state: Mapping[str, Any], tower_bundle_hash: str, sampler_plan: Any, seed: int,
               lineage_namespace: str) -> "PairingLineage":
        state_hash = initial_student_state_hash(state)
        sampler_hash = sampler_plan_hash(sampler_plan)
        lineage_id = sha256_json({
            "namespace": lineage_namespace, "seed": int(seed), "initial_student_state_hash": state_hash,
            "tower_bundle_hash": tower_bundle_hash, "sampler_plan_hash": sampler_hash,
        })
        return cls(lineage_id, state_hash, tower_bundle_hash, sampler_hash, int(seed))

    def condition_record(self, condition: str) -> dict[str, Any]:
        if condition not in {"rolling", "rf_distill"}:
            raise ValueError(condition)
        return {
            "condition": condition,
            "seed": self.seed,
            "pairing_lineage_id": self.pairing_lineage_id,
            "initial_student_state_hash": self.initial_student_state_hash,
            "tower_bundle_hash": self.tower_bundle_hash,
            "sampler_plan_hash": self.sampler_plan_hash,
            "pairing_validation_status": "validated",
        }


def validate_pairing_records(rolling: Mapping[str, Any], rf_distill: Mapping[str, Any]) -> None:
    fields = ("pairing_lineage_id", "initial_student_state_hash", "tower_bundle_hash", "sampler_plan_hash", "seed")
    for field in fields:
        if not rolling.get(field) or rolling.get(field) != rf_distill.get(field):
            raise ArtifactError(f"Fusion pairing mismatch: {field}")
    if rolling.get("condition") != "rolling" or rf_distill.get("condition") != "rf_distill":
        raise ArtifactError("Fusion condition labels are invalid.")
