"""Serializable training-only preprocessing bundles."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .artifacts import ArtifactError, sha256_array, sha256_json
from .constants import PROTOCOL_ID, SCHEMA_VERSION


@dataclass(frozen=True)
class FittedPreprocessorBundle:
    """A fit-once standardizer with an explicit validation transform boundary."""

    feature_names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    fit_years: tuple[int, ...]
    fit_row_count: int
    fit_data_hash: str
    transformer_name: str = "standard_score"
    schema_version: str = SCHEMA_VERSION
    protocol_version: str = PROTOCOL_ID
    _fit_complete: bool = True

    @classmethod
    def fit(cls, values: np.ndarray, *, feature_names: Iterable[str] | None = None,
            fit_years: Iterable[int], fit_row_count: int | None = None) -> "FittedPreprocessorBundle":
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] == 0:
            raise ValueError("Preprocessor fit values must be a non-empty 2-D array.")
        if not np.all(np.isfinite(array)):
            raise ArtifactError("Preprocessor fit data contains non-finite values.")
        names = tuple(feature_names or (f"feature_{i}" for i in range(array.shape[1])))
        if len(names) != array.shape[1] or len(set(names)) != len(names):
            raise ValueError("Feature names must match columns and be unique.")
        years = tuple(sorted({int(year) for year in fit_years}))
        if not years:
            raise ArtifactError("Preprocessor fit years must be non-empty.")
        mean = array.mean(axis=0)
        scale = array.std(axis=0, ddof=0)
        scale = np.where(scale == 0, 1.0, scale)
        return cls(
            feature_names=names,
            mean=mean,
            scale=scale,
            fit_years=years,
            fit_row_count=int(fit_row_count if fit_row_count is not None else array.shape[0]),
            fit_data_hash=sha256_array(array),
        )

    @classmethod
    def fit_training_only(cls, values: np.ndarray, *, feature_names: Iterable[str] | None = None,
                          fit_years: Iterable[int]) -> "FittedPreprocessorBundle":
        return cls.fit(values, feature_names=feature_names, fit_years=fit_years)

    @classmethod
    def fit_for_fold(cls, values: np.ndarray, *, feature_names: Iterable[str] | None = None,
                     fit_years: Iterable[int], validation_year: int) -> "FittedPreprocessorBundle":
        years = tuple(int(year) for year in fit_years)
        if not years or max(years) >= int(validation_year):
            raise ArtifactError("Fold preprocessor fit includes validation-year data.")
        return cls.fit(values, feature_names=feature_names, fit_years=years)

    def transform(self, values: np.ndarray, *, feature_names: Iterable[str] | None = None) -> np.ndarray:
        if not self._fit_complete:
            raise ArtifactError("Preprocessor is not fitted.")
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != len(self.feature_names):
            raise ValueError("Transform values do not match fitted feature shape.")
        if feature_names is not None and tuple(feature_names) != self.feature_names:
            raise ArtifactError("Transform feature order differs from fitted feature order.")
        if not np.all(np.isfinite(array)):
            raise ArtifactError("Transform data contains non-finite values.")
        output = (array - self.mean) / self.scale
        if not np.all(np.isfinite(output)):
            raise ArtifactError("Preprocessor produced non-finite transformed values.")
        return output

    def fit_transform(self, values: np.ndarray, **_: Any) -> np.ndarray:
        """Forbidden on a fitted bundle; prevents validation refit by construction."""
        raise ArtifactError("Validation-time fit_transform is forbidden; fit training data once, then transform.")

    def transform_validation(self, values: np.ndarray, *, feature_names: Iterable[str] | None = None) -> np.ndarray:
        return self.transform(values, feature_names=feature_names)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_version": self.protocol_version,
            "transformer_name": self.transformer_name,
            "feature_names": list(self.feature_names),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "fit_years": list(self.fit_years),
            "fit_row_count": self.fit_row_count,
            "fit_data_hash": self.fit_data_hash,
            "fit_policy": "training_only_transform_validation",
            "fit_complete": self._fit_complete,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "FittedPreprocessorBundle":
        if value.get("schema_version") != SCHEMA_VERSION or value.get("protocol_version") != PROTOCOL_ID:
            raise ArtifactError("Preprocessor schema/protocol mismatch.")
        if value.get("fit_policy") != "training_only_transform_validation":
            raise ArtifactError("Unsupported preprocessor fit policy.")
        return cls(
            feature_names=tuple(value["feature_names"]),
            mean=np.asarray(value["mean"], dtype=np.float64),
            scale=np.asarray(value["scale"], dtype=np.float64),
            fit_years=tuple(int(year) for year in value["fit_years"]),
            fit_row_count=int(value["fit_row_count"]),
            fit_data_hash=str(value["fit_data_hash"]),
            transformer_name=str(value.get("transformer_name", "standard_score")),
            schema_version=str(value["schema_version"]),
            protocol_version=str(value["protocol_version"]),
            _fit_complete=bool(value.get("fit_complete", True)),
        )

    @property
    def fingerprint(self) -> str:
        return sha256_json(self.to_dict())
