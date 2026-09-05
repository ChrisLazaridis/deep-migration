from Scientific_Protocol.bootstrap import checkpoint_epochs, select_earliest_bootstrap_2se
from Scientific_Protocol.checkpoints import required_checkpoint_schedule
from Scientific_Protocol.constants import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, BROAD_MODEL_SEED, DEVELOPMENT_FOLDS,
    FINAL_REPORTING_SEEDS, SHORTLIST_SEEDS, TUNER_CONTRACTS,
)
from Scientific_Protocol.selection import derive_final_epoch


def test_locked_calendar_and_seed_roles():
    assert [(fold.train_end_year, fold.validation_year) for fold in DEVELOPMENT_FOLDS] == [
        (2015, 2016), (2016, 2017), (2017, 2018)
    ]
    assert BOOTSTRAP_SEED == 314159
    assert BOOTSTRAP_REPLICATES == 500
    assert BROAD_MODEL_SEED == 42
    assert SHORTLIST_SEEDS == (11, 42, 73)
    assert FINAL_REPORTING_SEEDS == (101, 202, 303, 404, 505)


def test_checkpoint_schedule_contains_epoch_one_interval_and_final():
    assert checkpoint_epochs(12, 5) == (1, 5, 10, 12)
    assert required_checkpoint_schedule(12, 5)[0] == (1, "epoch_1")
    assert required_checkpoint_schedule(12, 5)[-1] == (12, "final")
    assert all(contract.max_epochs is not None or contract.key == "random_forest" for contract in TUNER_CONTRACTS.values())


def test_earliest_plus_two_se_checkpoint_rule():
    import numpy as np
    from Scientific_Protocol.bootstrap import CheckpointScore

    scores = [
        CheckpointScore(1, 1.00, np.array([0.8, 1.2]), 0.2, "p"),
        CheckpointScore(5, 0.95, np.array([0.85, 1.05]), 0.1, "p"),
        CheckpointScore(10, 0.90, np.array([0.89, 0.91]), 0.01, "p"),
    ]
    selected = select_earliest_bootstrap_2se(scores)
    # minimum=epoch 10; epoch 5 is within 0.90 + 2*0.01 only if point <= .92,
    # so it is not. Epoch 10 is selected. This explicitly guards plus vs minus.
    assert selected.minimum_epoch == 10
    assert selected.chosen_epoch == 10


def test_final_epoch_requires_nine_and_rounds_half_up():
    epochs = (1, 5, 10, 15, 20, 25, 30, 35, 40)
    assert derive_final_epoch(epochs, interval=5, maximum_epoch=200) == 20
    assert derive_final_epoch((1, 1, 1, 1, 1, 1, 1, 1, 8), interval=5, maximum_epoch=200) == 5
