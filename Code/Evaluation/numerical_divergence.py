"""Explicit numerical-domain validation for frozen prediction trajectories."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .flow import canonical_log_to_flow, FlowReconstructionError, FLOAT64_EXPM1_LOG_LIMIT

from Scientific_Protocol.artifacts import (
    ArtifactError,
    atomic_write_json,
    sha256_file,
    sha256_json,
)


NUMERICAL_DIVERGENCE_SCHEMA = "scientific_numerical_divergence_v1"
NUMERICAL_DIVERGENCE_POLICY_VERSION = "float64_expm1_domain_v1"


@dataclass(frozen=True)
class NumericalDomainReport:
    """Auditable result of checking one prediction batch."""

    valid: bool
    reason_codes: tuple[str, ...]
    predicted_log_finite: bool
    reconstructed_flow_finite: bool
    predicted_log_count: int
    finite_predicted_log_count: int
    predicted_log_nonfinite_count: int
    min_finite_predicted_log: float | None
    max_finite_predicted_log: float | None
    count_outside_real_flow_representable_range: int
    reconstructed_flow_nonfinite_count: int
    auxiliary_nonfinite_count: int
    numerical_representability_threshold: float
    affected_prediction_keys_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "numerical_validity": self.valid,
            "reason_codes": list(self.reason_codes),
            "predicted_log_finite": self.predicted_log_finite,
            "reconstructed_flow_finite": self.reconstructed_flow_finite,
            "predicted_log_count": self.predicted_log_count,
            "finite_predicted_log_count": self.finite_predicted_log_count,
            "predicted_log_nonfinite_count": self.predicted_log_nonfinite_count,
            "min_finite_predicted_log": self.min_finite_predicted_log,
            "max_finite_predicted_log": self.max_finite_predicted_log,
            "count_outside_real_flow_representable_range": (
                self.count_outside_real_flow_representable_range
            ),
            "reconstructed_flow_nonfinite_count": self.reconstructed_flow_nonfinite_count,
            "auxiliary_nonfinite_count": self.auxiliary_nonfinite_count,
            "numerical_representability_threshold": (
                self.numerical_representability_threshold
            ),
            "numerical_representability_threshold_hex": float(
                self.numerical_representability_threshold
            ).hex(),
            "float_dtype": "float64",
            "numpy_version": np.__version__,
            "numerical_divergence_policy_version": NUMERICAL_DIVERGENCE_POLICY_VERSION,
            "affected_prediction_keys_sha256": self.affected_prediction_keys_sha256,
        }


class NumericalDivergenceError(ArtifactError):
    """Only explicitly classified model-domain failure allowed to terminate a trajectory."""

    def __init__(self, report: NumericalDomainReport) -> None:
        self.report = report
        reason = ",".join(report.reason_codes) or "unknown"
        super().__init__(f"Numerical prediction domain failure: {reason}.")


def assess_prediction_domain(
    predicted_log: np.ndarray,
    *,
    prediction_keys: np.ndarray | None = None,
    auxiliary_outputs: Mapping[str, np.ndarray | None] | None = None,
) -> NumericalDomainReport:
    """Check log predictions without changing them or relying on overflow side effects."""
    values = np.asarray(predicted_log, dtype=np.float64).reshape(-1)
    finite = np.isfinite(values)
    finite_values = values[finite]
    outside = finite & (values > FLOAT64_EXPM1_LOG_LIMIT)
    auxiliary_nonfinite = np.zeros(values.shape, dtype=bool)

    reconstructed = np.full(values.shape, np.nan, dtype=np.float64)
    representable = finite & ~outside
    reconstructed_nonfinite = np.zeros(values.shape, dtype=bool)
    if representable.any():
        try:
            reconstructed[representable] = canonical_log_to_flow(
                values[representable], context="numerical-domain diagnostics"
            )
        except FlowReconstructionError:
            reconstructed_nonfinite = representable.copy()
        else:
            reconstructed_nonfinite = representable & ~np.isfinite(reconstructed)

    auxiliary_nonfinite_count = 0
    if auxiliary_outputs:
        for output in auxiliary_outputs.values():
            if output is not None:
                auxiliary_values = np.asarray(output, dtype=np.float64).reshape(-1)
                if auxiliary_values.size != values.size:
                    raise ArtifactError(
                        "Numerical-domain auxiliary-output inventory mismatch."
                    )
                nonfinite = ~np.isfinite(auxiliary_values)
                auxiliary_nonfinite_count += int(nonfinite.sum())
                auxiliary_nonfinite |= nonfinite

    reasons: list[str] = []
    if not finite.all():
        reasons.append("NONFINITE_PREDICTED_LOG")
    if outside.any():
        reasons.append("REAL_SCALE_FLOAT64_OVERFLOW")
    if reconstructed_nonfinite.any():
        reasons.append("NONFINITE_RECONSTRUCTED_FLOW")
    if auxiliary_nonfinite_count:
        reasons.append("NONFINITE_AUXILIARY_PREDICTION_OUTPUT")

    affected_hash = None
    affected = ~finite | outside | reconstructed_nonfinite | auxiliary_nonfinite
    if prediction_keys is not None:
        keys = np.asarray(prediction_keys)
        if keys.ndim != 2 or keys.shape[0] != values.shape[0]:
            raise ArtifactError("Numerical-domain prediction-key inventory mismatch.")
        affected_hash = sha256_json(
            keys[affected].astype(np.int64, copy=False).tolist()
        )

    return NumericalDomainReport(
        valid=not reasons,
        reason_codes=tuple(reasons),
        predicted_log_finite=bool(finite.all()),
        reconstructed_flow_finite=not bool(reconstructed_nonfinite.any() or outside.any()),
        predicted_log_count=int(values.size),
        finite_predicted_log_count=int(finite.sum()),
        predicted_log_nonfinite_count=int((~finite).sum()),
        min_finite_predicted_log=(
            None if not finite_values.size else float(finite_values.min())
        ),
        max_finite_predicted_log=(
            None if not finite_values.size else float(finite_values.max())
        ),
        count_outside_real_flow_representable_range=int(outside.sum()),
        reconstructed_flow_nonfinite_count=int(reconstructed_nonfinite.sum()),
        auxiliary_nonfinite_count=auxiliary_nonfinite_count,
        numerical_representability_threshold=FLOAT64_EXPM1_LOG_LIMIT,
        affected_prediction_keys_sha256=affected_hash,
    )


def validate_prediction_domain(
    predicted_log: np.ndarray,
    *,
    prediction_keys: np.ndarray | None = None,
    auxiliary_outputs: Mapping[str, np.ndarray | None] | None = None,
) -> NumericalDomainReport:
    report = assess_prediction_domain(
        predicted_log,
        prediction_keys=prediction_keys,
        auxiliary_outputs=auxiliary_outputs,
    )
    if not report.valid:
        raise NumericalDivergenceError(report)
    return report


def write_once_json(path: Path, payload: Mapping[str, Any], *, label: str) -> str:
    """Publish an immutable JSON artifact or validate its exact existing bytes."""
    if path.exists():
        try:
            existing = __import__("json").loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ArtifactError(f"Malformed immutable {label}: {exc}") from exc
        if existing != dict(payload):
            raise ArtifactError(f"Immutable {label} differs from requested content.")
        return sha256_file(path)
    return atomic_write_json(path, dict(payload))


def validate_divergent_prediction_ledger(
    *,
    raw_path: Path,
    expected_sha256: str,
    expected_diagnostics: Mapping[str, Any],
) -> None:
    """Verify the immutable failed-year ledger and its numerical diagnostics."""
    if not raw_path.is_file() or sha256_file(raw_path) != expected_sha256:
        raise ArtifactError("Numerical-divergence prediction ledger hash mismatch.")
    from Comparison.io import parquet_read_checked

    raw = parquet_read_checked(raw_path, expected_sha256)
    required = {"Predicted_Log_Flow", "Source_Index", "Destination_Index"}
    if not required <= set(raw):
        raise ArtifactError("Numerical-divergence prediction ledger is incomplete.")
    auxiliary_outputs = None
    if int(expected_diagnostics.get("auxiliary_nonfinite_count", 0)):
        required_auxiliary = {"Reference_Log", "Predicted_Residual"}
        if not required_auxiliary <= set(raw):
            raise ArtifactError(
                "Numerical-divergence ledger lacks auxiliary prediction outputs."
            )
        auxiliary_outputs = {
            "reference_log": raw["Reference_Log"].to_numpy(dtype=np.float64),
            "predicted_residual": raw["Predicted_Residual"].to_numpy(
                dtype=np.float64
            ),
        }
    report = assess_prediction_domain(
        raw["Predicted_Log_Flow"].to_numpy(dtype=np.float64),
        prediction_keys=raw[["Source_Index", "Destination_Index"]].to_numpy(
            dtype=np.int64
        ),
        auxiliary_outputs=auxiliary_outputs,
    )
    if report.valid or report.to_dict() != dict(expected_diagnostics):
        raise ArtifactError("Numerical-divergence diagnostics do not match its ledger.")
