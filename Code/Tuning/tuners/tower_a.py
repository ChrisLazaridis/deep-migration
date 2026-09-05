from Scientific_Protocol.constants import LOCKED_SEARCH_SPACES, TUNER_CONTRACTS
from Tuning.search_spaces import suggest_parameters, assert_no_epoch_parameter
from Tuning.trajectory import run_neural_trial

SEARCH_SPACE = LOCKED_SEARCH_SPACES["tower_a"]
CONTRACT = TUNER_CONTRACTS["tower_a"]


def suggest(trial):
    params = suggest_parameters(trial, "tower_a")
    assert_no_epoch_parameter(params)
    return params


def run_trial(adapter, fold, *, config, model_seed, checkpoint_epochs, bootstrap_plan, scorer):
    """Run Tower-A through the shared scoped checkpoint contract."""
    return run_neural_trial(adapter, fold, config=config, model_seed=model_seed,
                            checkpoint_epochs=checkpoint_epochs, bootstrap_plan=bootstrap_plan, scorer=scorer)
