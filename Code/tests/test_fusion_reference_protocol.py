import numpy as np
import torch

from Models.fusion_parliament import (
    fusion_objective_targets,
    rolling_log_reference_from_state,
)
def test_inference_rolling_reference_uses_only_prior_private_state():
    state = np.arange(8 * 2 * 2, dtype=np.float64).reshape(8, 2, 2)
    target_idx = 7
    expected = np.log1p(state[2:7]).mean(axis=0)

    reference = rolling_log_reference_from_state(state, target_idx)
    np.testing.assert_allclose(reference, expected.astype(np.float32), rtol=0, atol=1e-7)

    # The target year and all future rows must be invisible to the reference.
    future_changed = state.copy()
    future_changed[target_idx:] += 1_000_000.0
    np.testing.assert_allclose(
        rolling_log_reference_from_state(future_changed, target_idx), reference, rtol=0, atol=1e-7
    )

    # A prior private-state update (observed B.1 or recursive prediction) must
    # influence the next target's reference.
    history_changed = state.copy()
    history_changed[target_idx - 1] += 100.0
    assert not np.allclose(rolling_log_reference_from_state(history_changed, target_idx), reference)


def test_objectives_keep_residual_main_but_absolute_auxiliary_and_annual_surge():
    pred_residual = torch.tensor([0.4, -0.2])
    target_residual = torch.tensor([0.1, 0.3])
    log_flow_true = torch.tensor([2.0, 4.0])
    reference = torch.tensor([1.9, 3.7])
    previous = torch.tensor([1.0, 3.0])

    aux, pred_shock, true_shock = fusion_objective_targets(
        pred_residual,
        target_residual,
        log_flow_true,
        reference,
        previous,
        variant="rolling",
    )
    assert torch.equal(aux, log_flow_true)
    assert torch.equal(pred_shock, pred_residual + reference - previous)
    assert torch.equal(true_shock, target_residual + reference - previous)

    # Objective construction is identical for the uniform RF rolling-reference variant.
    aux_with, pred_delta_with, true_delta_with = fusion_objective_targets(
        pred_residual,
        target_residual,
        log_flow_true,
        reference,
        previous,
        variant="rf_distill",
    )
    assert torch.equal(aux_with, aux)
    assert torch.equal(pred_delta_with, pred_shock)
    assert torch.equal(true_delta_with, true_shock)
