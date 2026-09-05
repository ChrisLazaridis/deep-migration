"""Concrete fold-safe Random Forest adapter."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.folds import FoldAdapterCapability
from Tuning.tuners.rf import build_estimator
from .base import ConcreteAdapter, seed_everything


class RandomForestAdapter(ConcreteAdapter):
    """Direct log1p RF with the locked 1000-tree estimator contract."""

    def fit_trajectory(self, fold: FoldAdapterCapability, *, config: Mapping[str, Any], model_seed: int,
                       checkpoint_epochs: Sequence[int]):
        # Broad uses 42; shortlist reruns genuinely use 11/42/73.  The
        # immutable teacher ledger separately fixes random_state=42.
        seed_everything(model_seed)
        if not checkpoint_epochs:
            raise ArtifactError("RF adapter requires one persisted result checkpoint.")
        x = np.asarray(self.features.rf_train_x, dtype=np.float64)
        y = np.asarray(self.features.rf_train_y, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ArtifactError("RF fold rows are malformed or non-finite.")
        estimator = build_estimator(config, random_state=int(model_seed), n_jobs=1)
        estimator.fit(x, y)
        validation_x = np.asarray(self.features.rf_validation_x, dtype=np.float64)
        pairs = np.asarray(self.features.rf_validation_pairs, dtype=int)
        values = estimator.predict(validation_x)
        prediction = np.zeros_like(fold.prediction.prediction_eligible, dtype=np.float64)
        prediction[pairs[:, 0], pairs[:, 1]] = values
        state = {"estimator": estimator, "config": dict(config), "random_state": int(model_seed)}
        result = {}
        for epoch in checkpoint_epochs:
            result[int(epoch)] = self._trajectory(
                prediction, fold, state,
                diagnostics={"family": "random_forest", "target_scale": "direct_log1p",
                             "n_estimators": 1000, "random_state": int(model_seed), "train_rows": len(y),
                             "feature_count": int(x.shape[1]), "checkpoint_epoch": int(epoch)},
            )
        return result

    def fit_fold(self, fold: FoldAdapterCapability, *, config: Mapping[str, Any], model_seed: int = 42):
        """Return the actual fitted estimator for teacher-ledger production."""
        seed_everything(model_seed)
        estimator = build_estimator(config, random_state=int(model_seed), n_jobs=1)
        estimator.fit(np.asarray(self.features.rf_train_x), np.asarray(self.features.rf_train_y))
        return estimator
