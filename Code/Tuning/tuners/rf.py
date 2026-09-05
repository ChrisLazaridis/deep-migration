from typing import Any, Mapping

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.constants import LOCKED_SEARCH_SPACES, TUNER_CONTRACTS
from Tuning.search_spaces import suggest_parameters, assert_no_epoch_parameter

SEARCH_SPACE = LOCKED_SEARCH_SPACES["random_forest"]
CONTRACT = TUNER_CONTRACTS["random_forest"]


def suggest(trial):
    params = suggest_parameters(trial, "random_forest")
    assert_no_epoch_parameter(params)
    return params


def validate_config(config: Mapping[str, Any]) -> None:
    for key in ("n_estimators", "criterion", "bootstrap", "max_depth", "min_samples_leaf", "min_samples_split", "max_features", "max_samples"):
        if key not in config:
            raise ArtifactError(f"RF config missing {key}")
    if config["n_estimators"] != 1000 or config["criterion"] != "squared_error" or config["bootstrap"] is not True:
        raise ArtifactError("RF fixed tree contract was altered.")


def build_estimator(config: Mapping[str, Any], *, random_state: int = 42, n_jobs: int = 1):
    validate_config(config)
    try:
        from sklearn.ensemble import RandomForestRegressor
    except ImportError as exc:
        raise ArtifactError("scikit-learn is required for the RF adapter.") from exc
    return RandomForestRegressor(**dict(config), random_state=int(random_state), n_jobs=int(n_jobs))
