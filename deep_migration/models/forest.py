"""The random forest model."""

import math

import numpy as np
from sklearn import ensemble

from deep_migration import registry
from deep_migration.models import base


@registry.register_model("random_forest")
class RandomForest(base.Tunable, base.MigrationModel):
    """A random forest of log(1 + flow) on last year's flow.

    Attributes:
        n_estimators: Number of trees.
        max_depth: Deepest level of a tree. None sets no limit.
        min_samples_leaf: Fewest training rows in a leaf.
        min_samples_split: Fewest training rows in a node that is split.
        max_features: Share or rule of the inputs tried at every split.
        max_samples: Share of the training rows that every tree draws. None draws as many as
            there are rows.
        forest: The fitted scikit-learn forest.
    """

    trials = 100
    n_estimators = 1000

    def __init__(self, max_depth=None, min_samples_leaf=1, min_samples_split=2, max_features=1.0, max_samples=None):
        """Keep the settings of the forest.

        Args:
            max_depth: Deepest level of a tree, or None.
            min_samples_leaf: Fewest training rows in a leaf.
            min_samples_split: Fewest training rows in a node that is split.
            max_features: Share or rule of the inputs tried at every split.
            max_samples: Share of the training rows per tree, or None.
        """
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.max_samples = max_samples

    @staticmethod
    def suggest(trial):
        """Choose the settings of one trial.

        Args:
            trial: An Optuna trial.

        Returns:
            A dict of constructor arguments.
        """
        return {
            "max_depth": trial.suggest_categorical("max_depth", [8, 12, 16, 24, None]),
            "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [1, 2, 4, 8, 16]),
            "min_samples_split": trial.suggest_categorical("min_samples_split", [2, 4, 8, 16]),
            "max_features": trial.suggest_categorical("max_features", [0.25, 0.5, 0.75, 1.0, "sqrt"]),
            "max_samples": trial.suggest_categorical("max_samples", [0.6, 0.8, 1.0]),
        }

    @staticmethod
    def complexity(settings):
        """Return a sortable value that is lower for simpler settings.

        Args:
            settings: A dict as returned by `suggest`.

        Returns:
            A tuple that favours, in this order, a larger `min_samples_leaf`, a smaller
            `max_depth`, a larger `min_samples_split` and a smaller `max_samples`.
        """
        # max_features is left out: it changes which inputs a split may use, not how large the trees get.
        depth = math.inf if settings["max_depth"] is None else settings["max_depth"]
        return (-settings["min_samples_leaf"], depth, -settings["min_samples_split"], settings["max_samples"])

    def fit(self, train, seed):
        """Grow the forest.

        Args:
            train: The training rows with `flow` and `scaled_previous_flow_1`.
            seed: Seed of the rows that every tree draws.
        """
        self.forest = ensemble.RandomForestRegressor(
            n_estimators=self.n_estimators,
            criterion="squared_error",
            bootstrap=True,
            n_jobs=-1,
            random_state=seed,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            min_samples_split=self.min_samples_split,
            max_features=self.max_features,
            max_samples=self.max_samples,
        )
        log_flows = base.log_flow(train["flow"].to_numpy())  # [rows]
        self.forest.fit(self._inputs(train), log_flows)
        # Forecast on one core: it adds up the trees in a fixed order, so equal forests score exactly the same.
        self.forest.set_params(n_jobs=1)

    def predict(self, rows):
        """Forecast the migrants of every row.

        Args:
            rows: Table with `scaled_previous_flow_1`.

        Returns:
            Migrants [rows].
        """
        return np.expm1(self.forest.predict(self._inputs(rows)))  # [rows]

    def _inputs(self, rows):
        """Return the scaled flow of last year [rows, 1]."""
        return rows.select("scaled_previous_flow_1").to_numpy()  # [rows, 1]
