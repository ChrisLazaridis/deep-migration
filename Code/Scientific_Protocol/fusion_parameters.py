"""Canonical persisted-parameter handling for the locked Fusion search."""
from __future__ import annotations

from typing import Any, Mapping

from .artifacts import ArtifactError
from .constants import LOCKED_SEARCH_SPACES


RETIRED_FUSION_PARAMETERS = frozenset({
    "head_lr", "encoder_finetune_lr", "gate_width", "beta_max", "entropy_coefficient",
})


def normalize_fusion_parameters(params: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize concatenation Fusion parameters and derive the two head widths.

    Args:
        params: Candidate or persisted Fusion settings including ``head_geometry``.

    Returns:
        Parameter mapping with the declared scalar values and derived head widths.

    Raises:
        ArtifactError: If geometry is invalid or the settings include retired keys.
    """
    # 1. Reject obsolete controls and require a supported head geometry.
    if not isinstance(params, Mapping):
        raise ArtifactError("Fusion parameters must be a mapping.")
    retired = sorted(RETIRED_FUSION_PARAMETERS & set(params))
    if retired:
        raise ArtifactError(f"Retired Fusion parameters are forbidden: {retired}.")
    geometry = params.get("head_geometry")
    locked = tuple(LOCKED_SEARCH_SPACES["fusion_shared"]["head_geometry"]["values"])
    if not isinstance(geometry, str) or geometry not in locked:
        raise ArtifactError(
            f"Unsupported locked Fusion head geometry {geometry!r}; expected one of {locked}."
        )
    # 2. Cross-check any supplied derived dimensions before normalizing them.
    head_1_text, head_2_text = geometry.split("x", 1)
    expected = {"head_1": int(head_1_text), "head_2": int(head_2_text)}
    for name, derived in expected.items():
        if name in params and (
            isinstance(params[name], bool)
            or not isinstance(params[name], int)
            or params[name] != derived
        ):
            raise ArtifactError(
                f"Fusion {name}={params[name]!r} contradicts head_geometry={geometry!r}."
            )
    canonical = dict(params)
    canonical.update(expected)
    return {name: canonical[name] for name in sorted(canonical)}
