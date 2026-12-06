"""Exercise the fixed-default, optional HPO, and rolling resume contracts."""

import pytest

from Evaluation.run_rolling import _write_or_validate_roster
from Scientific_Protocol.constants import LOCKED_SEARCH_SPACES
from Scientific_Protocol.methodology_artifacts import ArtifactError
from Tuning.neural_presets import FUSION_ARCHITECTURE, FUSION_PRESET, TOWER_PRESETS
from Tuning.selection_registry import (
    MANDATORY_SELECTION_KEYS,
    NEURAL_SELECTION_KEYS,
    fusion_hpo_training_inputs,
    load_selection_registry,
    resolve_experiment_selections,
    selection_record,
    write_selection_registry,
)


def _comparison_selections():
    """Return minimal completed benchmark records using locked parameter values."""
    result = {}
    for family in MANDATORY_SELECTION_KEYS:
        if family == "surge_logistic":
            result[family] = selection_record(family=family, parameters={"C": 1.0})
            continue
        space = LOCKED_SEARCH_SPACES[family]
        is_minakawa = family.startswith("minakawa_")
        if is_minakawa:
            space = {**LOCKED_SEARCH_SPACES["minakawa_common"], **space}
        result[family] = selection_record(
            family=family,
            parameters={
                name: spec["values"][0] if spec["kind"] == "categorical" else spec["low"]
                for name, spec in space.items()
            },
            final_epoch_budget=10 if is_minakawa else None,
        )
    return result


def test_missing_benchmark_hpo_is_an_error(tmp_path):
    """Every mandatory benchmark must have a selected configuration."""
    path = tmp_path / "selection_registry.json"
    selections = _comparison_selections()
    selections.pop("surge_logistic")
    write_selection_registry(path, run_id="test", selections=selections)

    with pytest.raises(ArtifactError, match="Mandatory comparison HPO.*surge_logistic"):
        resolve_experiment_selections(path)


def test_fixed_defaults_cover_missing_and_partial_neural_hpo(tmp_path):
    """A partial registry uses the same fixed preset and remains on disk intact."""
    path = tmp_path / "selection_registry.json"
    selections = _comparison_selections()
    write_selection_registry(path, run_id="test", selections=selections)
    fixed = resolve_experiment_selections(path)["effective_selection"]
    assert set(NEURAL_SELECTION_KEYS) <= fixed["selections"].keys()
    assert fixed["selections"]["tower_a"]["final_epoch_budget"] == 100
    assert fixed["selections"]["tower_b"]["final_epoch_budget"] == 50
    assert fixed["selections"]["tower_c"]["final_epoch_budget"] == 100
    assert fixed["selections"]["fusion:rolling"]["selected_parameters"]["burn_in_epochs"] == 25
    assert fixed["selections"]["fusion:rf_distill"]["final_epoch_budget"] == 50
    selections["tower_a"] = selection_record(
        family="tower_a", parameters=TOWER_PRESETS["tower_a"], final_epoch_budget=5,
    )
    write_selection_registry(path, run_id="test", selections=selections)
    assert resolve_experiment_selections(path)["effective_selection"] == fixed
    assert "fusion:rolling" not in load_selection_registry(path)["selections"]


def test_complete_neural_hpo_is_architecture_bound_and_frozen_on_resume(tmp_path):
    """Use matched winners and reject selection or architecture drift on resume."""
    path = tmp_path / "selection_registry.json"
    # 1. Produce both compatible Fusion winners from a common prerequisite set.
    selections = _comparison_selections()
    for family, parameters in TOWER_PRESETS.items():
        selections[family] = selection_record(family=family, parameters=parameters, final_epoch_budget=5)
    for condition, budget in (("rolling", 5), ("rf_distill", 10)):
        selections[f"fusion:{condition}"] = selection_record(
            family="fusion", condition=condition, parameters=FUSION_PRESET,
            final_epoch_budget=budget, hpo_protocol={
                "fusion_architecture": FUSION_ARCHITECTURE,
                "training_inputs": fusion_hpo_training_inputs(selections),
            },
        )
    write_selection_registry(path, run_id="test", selections=selections)
    effective = resolve_experiment_selections(path, require_neural=True)["effective_selection"]
    assert effective["neural_selection_source"] == "hpo"
    assert effective["selections"]["fusion:rf_distill"]["final_epoch_budget"] == 10
    assert _write_or_validate_roster(tmp_path, (), effective_selection=effective)["effective_selection"] == effective

    # 2. A stale record cannot drive a resumed experiment.
    selections["fusion:rolling"]["hpo_protocol"]["fusion_architecture"] = "other"
    write_selection_registry(path, run_id="test", selections=selections)
    with pytest.raises(ArtifactError, match="another Fusion architecture"):
        resolve_experiment_selections(path, require_neural=True)
    fixed = resolve_experiment_selections(path)["effective_selection"]
    with pytest.raises(ArtifactError, match="Existing rolling roster differs"):
        _write_or_validate_roster(tmp_path, (), effective_selection=fixed)
