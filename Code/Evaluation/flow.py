"""Canonical conversion from predicted log-flow to physical flow."""
from __future__ import annotations

import numpy as np

from Scientific_Protocol.artifacts import ArtifactError


FLOAT64_EXPM1_LOG_LIMIT = float(np.log(np.finfo(np.float64).max))


class FlowReconstructionError(ArtifactError):
    """A prediction cannot be represented as a finite physical flow."""


def canonical_log_to_flow(
    predicted_log: np.ndarray | list[float] | tuple[float, ...] | float,
    *,
    context: str = "evaluation",
) -> np.ndarray:
    """Convert finite log-flow predictions without repairing numerical errors.

    Values below zero after ``expm1`` are physically floored at zero.  Values
    outside the finite float64 ``expm1`` domain and all non-finite inputs are
    rejected before conversion.
    """
    values = np.asarray(predicted_log, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise FlowReconstructionError(
            f"{context}: predicted log-flow contains non-finite values."
        )
    if np.any(values > FLOAT64_EXPM1_LOG_LIMIT):
        raise FlowReconstructionError(
            f"{context}: predicted log-flow exceeds finite float64 expm1 range."
        )
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            flow = np.expm1(values)
    except FloatingPointError as exc:
        raise FlowReconstructionError(
            f"{context}: float64 expm1 overflow or invalid result."
        ) from exc
    flow = np.maximum(flow, 0.0)
    if not np.all(np.isfinite(flow)):
        raise FlowReconstructionError(
            f"{context}: reconstructed physical flow is non-finite."
        )
    return flow
