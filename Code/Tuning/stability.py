"""Numerical-stability checks shared by concrete tuning adapters."""
from __future__ import annotations

import math
import numbers
from typing import Any, Mapping

import torch

from Scientific_Protocol.methodology_artifacts import CandidateInfeasible


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, torch.Tensor):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


class InfeasibleTrialError(CandidateInfeasible):
    """A trial cannot continue because numerical state is non-finite."""

    def __init__(self, reason: str, diagnostics: Mapping[str, Any] | None = None):
        safe_diagnostics = _json_safe(dict(diagnostics or {}))
        super().__init__(reason, safe_diagnostics)
        self.args = (f"Infeasible trial: {self.reason}",)


def norm_summary(values: torch.Tensor) -> dict[str, Any]:
    """Return JSON-safe L2-per-row diagnostics without imposing a norm threshold."""
    tensor = values.detach()
    if tensor.ndim == 0:
        rows = tensor.reshape(1, 1)
    elif tensor.ndim == 1:
        rows = tensor.reshape(-1, 1)
    else:
        rows = tensor.reshape(tensor.shape[0], -1)
    norms = torch.linalg.vector_norm(rows.to(device="cpu", dtype=torch.float64), ord=2, dim=1)
    finite_mask = torch.isfinite(norms)
    finite_norms = norms[finite_mask]
    summary: dict[str, Any] = {"finite": bool(finite_mask.all().item())}
    if finite_norms.numel() == 0:
        summary.update({"mean": None, "std": None, "median": None, "p95": None, "max": None})
        return summary
    summary.update({
        "mean": float(finite_norms.mean().item()),
        "std": float(finite_norms.std(unbiased=False).item()),
        "median": float(finite_norms.median().item()),
        "p95": float(torch.quantile(finite_norms, 0.95).item()),
        "max": float(finite_norms.max().item()),
    })
    return summary


def assert_finite_tensor(values: torch.Tensor, *, label: str) -> None:
    if not bool(torch.isfinite(values).all().item()):
        raise InfeasibleTrialError(
            "nonfinite_tensor",
            {"label": label, "shape": list(values.shape), "l2_per_row": norm_summary(values)},
        )


def _nonfinite_path(value: Any, path: str) -> str | None:
    if isinstance(value, torch.Tensor):
        return path if not bool(torch.isfinite(value).all().item()) else None
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return path if not math.isfinite(float(value)) else None
    if isinstance(value, Mapping):
        for key, item in value.items():
            result = _nonfinite_path(item, f"{path}.{key}")
            if result is not None:
                return result
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            result = _nonfinite_path(item, f"{path}[{index}]")
            if result is not None:
                return result
    return None


def assert_finite_module_state(module_or_state: Any, *, label: str) -> None:
    state = module_or_state.state_dict() if hasattr(module_or_state, "state_dict") else module_or_state
    path = _nonfinite_path(state, label)
    if path is not None:
        raise InfeasibleTrialError("nonfinite_state", {"label": label, "path": path})
