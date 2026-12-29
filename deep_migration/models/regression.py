"""Regression models: two gravity models of flows and a classifier of surges."""

import numpy as np
from sklearn import linear_model

from deep_migration import registry
from deep_migration.models import base


@registry.register_model("gravity_model")
class GravityModel(base.Tunable, base.MigrationModel):
    """A ridge regression of log(1 + flow) on the gravity variables and the year.

    This is the specification of Caballero Reina et al. (2024) with a ridge penalty that tuning
    chooses; the smallest penalty is practically their least-squares fit.

    Attributes:
        alpha: Strength of the penalty. Larger is stronger.
        train_years: The years seen in `fit` [train_years], one 0/1 input each.
        regression: The fitted scikit-learn regression.
    """

    uses_seed = False
    pair_features = ("distance_km", "migrant_stock", "shares_border", "common_official_language")
    country_features = ("population", "gdp_per_capita", "unemployment")
    # The strongest penalty comes first, because the first of the best settings wins.
    grid = ({"alpha": 100000}, {"alpha": 10000}, {"alpha": 1000}, {"alpha": 100}, {"alpha": 10}, {"alpha": 1})

    def __init__(self, alpha=1.0):
        """Keep the strength of the penalty.

        Args:
            alpha: Positive strength of the penalty.
        """
        self.alpha = alpha

    def fit(self, train, seed):
        """Fit the regression.

        Args:
            train: The training rows with `flow`.
            seed: Not used.
        """
        self.train_years = train["year"].unique().sort().to_numpy()  # [train_years]
        log_flows = base.log_flow(train["flow"].to_numpy())  # [rows]
        self.regression = linear_model.Ridge(alpha=self.alpha)
        self.regression.fit(self._inputs(train), log_flows)

    def predict(self, rows):
        """Forecast the migrants of every row.

        Args:
            rows: Table with `year`, `scaled_previous_flow_1` and the covariates.

        Returns:
            Migrants [rows].
        """
        return np.expm1(self.regression.predict(self._inputs(rows)))  # [rows]

    def _inputs(self, rows):
        """Return the regression inputs of the rows [rows, covariates + train_years]."""
        sides = [f"{side}_{name}" for side in ("origin", "destination") for name in self.country_features]
        covariates = rows.select("scaled_previous_flow_1", *self.pair_features, *sides).to_numpy()  # [rows, covariates]
        # A year not seen in training has only zeros here. The year effects sum to 0, so it gets their average.
        years = rows["year"].to_numpy()[:, None] == self.train_years  # [rows, train_years]
        return np.hstack([covariates, years])  # [rows, covariates + train_years]


@registry.register_model("poisson_gravity")
class PoissonGravity(GravityModel):
    """The gravity model estimated by Poisson pseudo-maximum likelihood (Santos Silva and Tenreyro 2006).

    It has the inputs and year effects of `GravityModel`, but it learns the flows in migrants rather
    than log(1 + flow), with a ridge penalty that tuning chooses.

    Attributes:
        alpha: Strength of the penalty. Larger is stronger.
        train_years: The years seen in `fit` [train_years], one 0/1 input each.
        regression: The fitted scikit-learn regression.
    """

    # The strongest penalty comes first, because the first of the best settings wins.
    grid = (
        {"alpha": 100},
        {"alpha": 10},
        {"alpha": 1},
        {"alpha": 0.1},
        {"alpha": 0.01},
        {"alpha": 0.001},
        {"alpha": 0.0001},
        {"alpha": 0.00001},
        {"alpha": 0.000001},  # practically no penalty
    )

    def fit(self, train, seed):
        """Fit the regression.

        Args:
            train: The training rows with `flow`.
            seed: Not used.
        """
        self.train_years = train["year"].unique().sort().to_numpy()  # [train_years]
        # Newton steps converge here; the default solver stops early on flows of very different sizes.
        self.regression = linear_model.PoissonRegressor(alpha=self.alpha, solver="newton-cholesky", max_iter=1000)
        self.regression.fit(self._inputs(train), train["flow"].to_numpy())  # [rows]

    def predict(self, rows):
        """Forecast the migrants of every row.

        Args:
            rows: Table with `year`, `scaled_previous_flow_1` and the covariates.

        Returns:
            Migrants [rows].
        """
        return self.regression.predict(self._inputs(rows))  # [rows]


@registry.register_model("surge_classifier")
class SurgeLogisticRegression(base.Tunable, base.SurgeClassifier):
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
            train: The training rows with `flow`, `previous_flow_1` and `scaled_previous_flow_1`.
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
            rows: Table with `scaled_previous_flow_1`.

        Returns:
            Probabilities between 0 and 1 [rows].
        """
        return self.regression.predict_proba(self._inputs(rows))[:, 1]  # [rows]

    def _inputs(self, rows):
        """Return the scaled flow of last year [rows, 1]."""
        return rows.select("scaled_previous_flow_1").to_numpy()  # [rows, 1]
