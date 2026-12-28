"""The regression baselines: a gravity model of flows and a classifier of surges."""

import numpy as np
import polars as pl
from sklearn import linear_model

from deep_migration import registry
from deep_migration.models import base


@registry.register_model("gravity_model")
class GravityModel(base.MigrationModel):
    """A linear regression of log(1 + flow) on the gravity variables and the year.

    This is the specification of Caballero Reina et al. (2024). It is not tuned.

    Attributes:
        train_years: The years seen in `fit` [train_years], one 0/1 input each.
        regression: The fitted scikit-learn regression.
    """

    uses_seed = False
    needs_reported_previous = True
    pair_features = ("distance_km", "migrant_stock", "shares_border", "common_official_language")
    country_features = ("population", "gdp_per_capita", "unemployment")

    def fit(self, train, seed):
        """Fit the regression.

        Args:
            train: The training rows with `flow`.
            seed: Not used.
        """
        self.train_years = train["year"].unique().sort().to_numpy()  # [train_years]
        log_flows = base.log_flow(train["flow"].to_numpy())  # [rows]
        self.regression = linear_model.LinearRegression()
        self.regression.fit(self._inputs(train), log_flows)

    def predict(self, rows):
        """Forecast the migrants of every row.

        Args:
            rows: Table with `year`, `previous_flow_1` and the covariates.

        Returns:
            Migrants [rows].
        """
        return np.expm1(self.regression.predict(self._inputs(rows)))  # [rows]

    def _inputs(self, rows):
        """Return the regression inputs of the rows [rows, covariates + train_years]."""
        sides = ("origin", "destination")
        logged = [f"{side}_{name}" for side in sides for name in self.country_features]
        covariates = rows.select(
            pl.col(*logged, "distance_km").log(),
            pl.col("previous_flow_1", "migrant_stock").log1p(),
            pl.col("shares_border", "common_official_language").cast(pl.Float64),
        ).to_numpy()  # [rows, covariates]
        # A year not seen in training has only zeros here, so it gets the average year effect.
        years = rows["year"].to_numpy()[:, None] == self.train_years  # [rows, train_years]
        return np.hstack([covariates, years])  # [rows, covariates + train_years]


@registry.register_model("surge_classifier")
class SurgeLogisticRegression(base.Baseline, base.SurgeClassifier):
    """A logistic regression of whether a flow surges on the size of last year's flow.

    Attributes:
        alpha: Strength of the penalty. Larger is stronger.
        regression: The fitted scikit-learn regression.
    """

    uses_seed = False
    # The strongest penalty comes first, because the first of the best settings wins.
    grid = ({"alpha": 100}, {"alpha": 10}, {"alpha": 1}, {"alpha": 0.1}, {"alpha": 0.01})

    def __init__(self, alpha=1.0):
        """Keep the strength of the penalty.

        Args:
            alpha: Positive strength of the penalty.
        """
        self.alpha = alpha

    def fit(self, train, seed):
        """Learn which flows surge. Both kinds of flow get the same total weight.

        Args:
            train: The training rows with `flow` and `previous_flow_1`.
            seed: Not used.
        """
        surged = base.is_surge(train["flow"].to_numpy(), train["previous_flow_1"].to_numpy())  # [rows]
        self.regression = linear_model.LogisticRegression(
            alpha=self.alpha, class_weight="balanced", random_state=0, solver="lbfgs", max_iter=1000
        )
        self.regression.fit(self._inputs(train), surged)

    def predict(self, rows):
        """Forecast the probability that each flow surges.

        Args:
            rows: Table with `previous_flow_1`.

        Returns:
            Probabilities between 0 and 1 [rows].
        """
        return self.regression.predict_proba(self._inputs(rows))[:, 1]  # [rows]

    def _inputs(self, rows):
        """Return log(1 + previous_flow_1) of the rows [rows, 1]."""
        return base.log_flow(rows["previous_flow_1"].to_numpy())[:, None]  # [rows, 1]
