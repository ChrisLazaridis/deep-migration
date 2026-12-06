from __future__ import annotations

from dataclasses import replace

import pytest

from Scientific_Protocol.constants import TUNER_CONTRACTS
from Scientific_Protocol.methodology_artifacts import ArtifactError
from Training.providers import SyntheticCutoffProvider
from Tuning.canonical_hpo import (
    frozen_experiment_config,
    validate_frozen_config,
    validate_provider_payloads,
)


def test_canonical_payload_validation_covers_each_phase_and_frozen_fold(tmp_path):
    config = replace(
        frozen_experiment_config(),
        data_root=tmp_path / "data",
        output_root=tmp_path / "out",
        device="cpu",
    )
    provider = SyntheticCutoffProvider()

    payloads = validate_provider_payloads(
        config, family="random_forest", provider=provider,
    )

    assert set(payloads) == {"broad", "confirmation"}
    assert {(call["phase"], call["train_cutoff_year"], call["validation_year"])
            for call in provider.calls} == {
        ("broad", 2015, 2016), ("broad", 2016, 2017), ("broad", 2017, 2018),
        ("confirmation", 2015, 2016), ("confirmation", 2016, 2017),
        ("confirmation", 2017, 2018),
    }


def test_fusion_payload_validation_omits_the_unused_broad_fold(tmp_path):
    config = replace(
        frozen_experiment_config(),
        data_root=tmp_path / "data",
        output_root=tmp_path / "out",
        device="cpu",
    )
    provider = SyntheticCutoffProvider()

    payloads = validate_provider_payloads(config, family="fusion", provider=provider)

    assert set(payloads["broad"]) == {"fold_2017", "fold_2018"}
    assert set(payloads["confirmation"]) == {
        "fold_2016", "fold_2017", "fold_2018",
    }
    assert {(call["phase"], call["validation_year"]) for call in provider.calls} == {
        ("broad", 2017), ("broad", 2018),
        ("confirmation", 2016), ("confirmation", 2017), ("confirmation", 2018),
    }


def test_fusion_amendment_matches_the_shared_protocol_contract():
    config = frozen_experiment_config()

    assert config.hpo_trial_budgets["fusion"] == 30
    assert TUNER_CONTRACTS["fusion"].broad_trials == 30
    assert config.fusion_broad_fold_ids == ("fold_2017", "fold_2018")
    assert config.fusion_confirmation_top_k == 3


def test_canonical_hpo_rejects_confirmation_seed_drift():
    config = replace(frozen_experiment_config(), confirmation_seeds=(1, 2, 3))

    with pytest.raises(ArtifactError, match="confirmation seeds"):
        validate_frozen_config(config, family="random_forest")


def test_canonical_hpo_rejects_sampler_seed_drift():
    config = replace(frozen_experiment_config(), sampler_seed=123)

    with pytest.raises(ArtifactError, match="sampler seed"):
        validate_frozen_config(config, family="random_forest")


def test_frozen_config_resolves_repository_output_root():
    """Resolve the canonical graph root and isolate outputs by architecture."""
    from Tuning.neural_presets import FUSION_ARCHITECTURE

    config = frozen_experiment_config()
    repository_root = config.data_root.parents[1]

    assert config.data_root == repository_root / "Code" / "Graph_data"
    assert config.output_root == repository_root / "Results" / "oecd_temporal_migration" / FUSION_ARCHITECTURE
