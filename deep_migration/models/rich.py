"""Models that forecast from five years of past flows and from all covariates."""

import abc
import math

import numpy as np
import polars as pl
import xgboost
from sklearn import ensemble
from sklearn import linear_model

from deep_migration import registry
from deep_migration.models import base
from deep_migration.models import forest
from deep_migration.models import regression

# The covariates of a corridor.
PAIR_FEATURES = (
    "distance_km",
    "shares_border",
    "common_official_language",
    "colonial_tie",
    "visa_needed",
    "migrant_stock",
    "people_closer",
)
# The covariates of a country.
COUNTRY_FEATURES = (
    "gdp",
    "gdp_per_capita",
    "population",
    "inflation",
    "unemployment",
    "foreign_investment",
    "trade_share",
    "urban_share",
    "women_in_labour_force",
    "under5_mortality",
    "life_expectancy",
    "conflict_deaths",
    "armed_conflict",
    "war",
    "share_christian",
    "share_jewish",
    "share_muslim",
    "share_hindu",
    "share_buddhist",
    "share_not_religious",
    "temperature",
    "precipitation",
    "rainy_days",
    "temperature_anomaly",
    "precipitation_anomaly",
    "rainy_days_anomaly",
)


class RichModel(base.Tunable, base.MigrationModel):
    """Learns how log(1 + flow) changes from the year before, from all inputs.

    The inputs are the scaled flows of the last five years, the corridor covariates, the covariates of
    both countries and the `<covariate>_known` columns, if there are any. The forecast adds the learned change to last year's flow.
    Subclasses only create the regression.

    Attributes:
        regressor: The regression of the change, fitted by `fit`.
    """

    history_years = 5
    pair_features = PAIR_FEATURES
    country_features = COUNTRY_FEATURES

    def input_names(self, rows):
        """Return the names of the input columns of a table, in the order the regression gets them."""
        past_flows = [f"scaled_previous_flow_{lag}" for lag in range(1, self.history_years + 1)]
        sides = [f"{side}_{name}" for side in ("origin", "destination") for name in self.country_features]
        return [*past_flows, *self.pair_features, *sides, *base.known_columns(rows)]

    def fit(self, train, seed):
        """Learn the change in log(1 + flow) from the year before.

        Args:
            train: The training rows with `flow`, `previous_flow_1` and the inputs.
            seed: Seed for anything random.
        """
        change = base.log_change(train["flow"].to_numpy(), train["previous_flow_1"].to_numpy())  # [rows]
        self.regressor = self._build_regressor(seed)
        self.regressor.fit(self._inputs(train), change)

    def predict(self, rows):
        """Forecast the migrants of every row.

        Args:
            rows: Table with `previous_flow_1` and the inputs.

        Returns:
            Migrants [rows].
        """
        change = self.regressor.predict(self._inputs(rows))  # [rows]
        log_flows = base.log_flow(rows["previous_flow_1"].to_numpy()) + change  # [rows]
        return np.expm1(log_flows)  # [rows]

    @abc.abstractmethod
    def _build_regressor(self, seed):
        """Return an unfitted regression with the settings of the model.

        Args:
            seed: Seed for anything random.
        """

    def _inputs(self, rows):
        """Return the inputs of the rows [rows, inputs]."""
        return rows.select(self.input_names(rows)).to_numpy()  # [rows, inputs]


@registry.register_model("boosted_trees")
class BoostedTrees(RichModel):
    """Gradient boosted trees (XGBoost) with squared error.

    Attributes:
        MAX_ROUNDS: Most boosting rounds that tuning tries.
        rounds: Number of boosting rounds, one tree each.
        learning_rate: Share of every new tree that is added.
        max_depth: Deepest level of a tree.
        min_child_weight: Fewest training rows in a leaf.
        subsample: Share of the training rows that every tree draws.
        colsample_bytree: Share of the inputs that every tree draws.
        reg_lambda: Strength of the penalty on the values of the leaves.
        regressor: The fitted XGBoost regression.
    """

    MAX_ROUNDS = 1000

    def __init__(
        self,
        rounds=500,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=10.0,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
    ):
        """Keep the settings of the trees.

        Args:
            rounds: Number of boosting rounds.
            learning_rate: Share of every new tree that is added.
            max_depth: Deepest level of a tree.
            min_child_weight: Fewest training rows in a leaf.
            subsample: Share of the training rows per tree.
            colsample_bytree: Share of the inputs per tree.
            reg_lambda: Strength of the penalty on the leaf values.
        """
        self.rounds = rounds
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda

    @staticmethod
    def suggest(trial):
        """Choose the settings of one trial.

        Args:
            trial: An Optuna trial.

        Returns:
            A dict of constructor arguments.
        """
        return {
            "rounds": trial.suggest_int("rounds", 100, BoostedTrees.MAX_ROUNDS, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 300, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 100, log=True),
        }

    def fit(self, train, seed):
        """Grow the trees on the device of the model.

        Args:
            train: The training rows with `flow`, `previous_flow_1` and the inputs.
            seed: Seed of the rows and inputs that every tree draws.
        """
        super().fit(train, seed)
        # Forecast on the CPU, where the tables are. A model fitted on a GPU then works on any computer.
        self.regressor.get_booster().set_param({"device": "cpu"})

    def contributions(self, rows):
        """Return how much every input moves the forecast change of every row (SHAP values).

        Args:
            rows: Table with the inputs.

        Returns:
            A table [rows, inputs] with one column per name of `input_names`, in units of
            log(1 + flow). The constant term of the trees is left out.
        """
        matrix = xgboost.DMatrix(self._inputs(rows))  # [rows, inputs]
        values = self.regressor.get_booster().predict(matrix, pred_contribs=True)  # [rows, inputs + 1]
        return pl.DataFrame(values[:, :-1], schema=self.input_names(rows), orient="row")  # [rows, inputs]

    def _build_regressor(self, seed):
        """Return the unfitted XGBoost regression.

        Args:
            seed: Seed of the rows and inputs that every tree draws.
        """
        return xgboost.XGBRegressor(
            n_estimators=self.rounds,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            tree_method="hist",
            objective="reg:squarederror",
            device=self.device,
            random_state=seed,
        )


@registry.register_model("random_forest_rich")
class RandomForestRich(RichModel, forest.RandomForest):
    """A random forest with all inputs.

    It has the settings of `forest.RandomForest`, but its own search.

    Attributes:
        regressor: The fitted scikit-learn forest.
    """

    n_estimators = 300

    @staticmethod
    def suggest(trial):
        """Choose the settings of one trial.

        With this many inputs large leaves forecast as well as small ones and are much faster to grow.

        Args:
            trial: An Optuna trial.

        Returns:
            A dict of constructor arguments.
        """
        return {
            "max_depth": trial.suggest_categorical("max_depth", [8, 12, 16, 24, None]),
            "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [8, 16, 32, 64, 128]),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.25, 0.5, 0.75]),
            "max_samples": trial.suggest_categorical("max_samples", [0.6, 0.8, 1.0]),
        }

    @staticmethod
    def complexity(settings):
        """Return a sortable value that is lower for simpler settings.

        Args:
            settings: A dict as returned by `suggest`.

        Returns:
            A tuple that favours, in this order, a larger `min_samples_leaf`, a smaller `max_depth`
            and a smaller `max_samples`.
        """
        depth = math.inf if settings["max_depth"] is None else settings["max_depth"]
        return (-settings["min_samples_leaf"], depth, settings["max_samples"])

    def fit(self, train, seed):
        """Grow the forest on all cores.

        Args:
            train: The training rows with `flow`, `previous_flow_1` and the inputs.
            seed: Seed of the rows and inputs that every tree draws.
        """
        super().fit(train, seed)
        # Forecast on one core: it adds up the trees in a fixed order, so equal forests score exactly the same.
        self.regressor.set_params(n_jobs=1)

    def _build_regressor(self, seed):
        """Return the unfitted scikit-learn forest.

        Args:
            seed: Seed of the rows and inputs that every tree draws.
        """
        return ensemble.RandomForestRegressor(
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


@registry.register_model("ridge_rich")
class RidgeRich(RichModel):
    """A ridge regression with all inputs.

    Attributes:
        alpha: Strength of the penalty. Larger is stronger.
        regressor: The fitted scikit-learn regression.
    """

    uses_seed = False
    # The strongest penalty comes first. With this many inputs it is stronger than any of the gravity model.
    grid = ({"alpha": 1000000}, *regression.GravityModel.grid)

    def __init__(self, alpha=1.0):
        """Keep the strength of the penalty.

        Args:
            alpha: Positive strength of the penalty.
        """
        self.alpha = alpha

    def _build_regressor(self, seed):
        """Return the unfitted ridge regression.

        Args:
            seed: Not used.
        """
        return linear_model.Ridge(alpha=self.alpha)
