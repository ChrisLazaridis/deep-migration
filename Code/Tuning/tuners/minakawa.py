from Scientific_Protocol.constants import LOCKED_SEARCH_SPACES, TUNER_CONTRACTS
from Tuning.search_spaces import suggest_minakawa_parameters, assert_no_epoch_parameter
from Tuning.trajectory import run_neural_trial

VARIANTS = ("ggae_gravity", "mlp_paper", "mlp_rich")


def contract(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    return TUNER_CONTRACTS[f"minakawa_{variant}"]


def search_space(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    return {**LOCKED_SEARCH_SPACES["minakawa_common"], **LOCKED_SEARCH_SPACES[f"minakawa_{variant}"]}


def suggest(trial, variant):
    params = suggest_minakawa_parameters(trial, variant)
    assert_no_epoch_parameter(params)
    return params


def anchor_slots(*, broad_trials: int = 40, anchor_count: int = 2) -> tuple[int, ...]:
    if anchor_count < 0 or anchor_count > broad_trials:
        raise ValueError("Minakawa anchors must consume, not extend, broad trial slots.")
    return tuple(range(anchor_count))


def run_trial(adapter, fold, *, config, model_seed, checkpoint_epochs, bootstrap_plan, scorer):
    return run_neural_trial(adapter, fold, config=config, model_seed=model_seed,
                            checkpoint_epochs=checkpoint_epochs, bootstrap_plan=bootstrap_plan, scorer=scorer)
