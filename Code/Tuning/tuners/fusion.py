from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.constants import LOCKED_SEARCH_SPACES, TUNER_CONTRACTS
from Tuning.search_spaces import suggest_fusion_parameters, assert_no_epoch_parameter
from Tuning.trajectory import run_neural_trial

SEARCH_SPACE = {**LOCKED_SEARCH_SPACES["fusion_shared"], **LOCKED_SEARCH_SPACES["fusion_rf_only"]}
CONTRACT = TUNER_CONTRACTS["fusion"]


def suggest(trial):
    params = suggest_fusion_parameters(trial)
    if params["head_2"] > params["head_1"]:
        raise ArtifactError("Fusion head_2 cannot exceed head_1.")
    assert_no_epoch_parameter(params)
    return params


def validate_shared_configuration(params):
    if params["head_2"] > params["head_1"]:
        raise ArtifactError("Fusion shared configuration has invalid head geometry.")


def run_condition_trial(adapter, fold, *, config, model_seed, checkpoint_epochs, bootstrap_plan, scorer):
    """Run one paired Fusion condition; adapter must validate pairing upstream."""
    return run_neural_trial(adapter, fold, config=config, model_seed=model_seed,
                            checkpoint_epochs=checkpoint_epochs, bootstrap_plan=bootstrap_plan, scorer=scorer)
