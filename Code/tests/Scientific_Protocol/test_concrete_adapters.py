import numpy as np
import pytest

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.teacher_ledger import generate_teacher_frame
from Tuning.orchestration import run_bounded_smoke


@pytest.mark.parametrize("study_key", [
    "tower_a", "tower_b", "tower_c", "minakawa_ggae_gravity",
    "minakawa_mlp_paper", "minakawa_mlp_rich", "random_forest", "fusion",
])
def test_concrete_adapter_bounded_smoke(study_key, tmp_path):
    """The concrete family adapter completes its bounded test-only run."""
    result = run_bounded_smoke(study_key, output_root=tmp_path)
    assert result["production_eligible"] is False
    assert result["test_accessed"] is False
    assert result["selected_epoch"] in {1, 2}
    assert not (tmp_path / "COMPLETED.json").exists()
    if study_key == "fusion":
        diagnostics = result["selected_checkpoint_diagnostics"]
        assert diagnostics["canonical_model_class"].endswith("ConcatFusionNet")
        assert diagnostics["cagrad_invoked"] is True
        assert diagnostics["cagrad_task_count"] == 7
        assert diagnostics["batch_size"] == 4096
        assert diagnostics["scheduler_step_size"] == 100
        assert diagnostics["scheduler_gamma"] == 0.5
        assert set(diagnostics["optimizer_groups"]) == {
            "tower_a", "tower_b", "tower_c", "fusion"
        }
        assert result["pairing"]["rolling"]["sampler_plan_hash"] == (
            result["pairing"]["rf_distill"]["sampler_plan_hash"]
        )


def test_teacher_generation_preserves_unavailable_rows_and_unique_keys():
    rows = []
    for year in (1995, 1996, 1997):
        rows.extend([
            {"year": year, "source_idx": 0, "destination_idx": 1, "feature_0": float(year), "fitted_feature_eligible": True},
        ])
    frame = __import__("pandas").DataFrame(rows)

    def callback(fit_rows, target_rows):
        return {
            "pred_log": np.array([1.0 if len(fit_rows) else np.nan]),
            "fitted_mask": np.array([True]),
            "available_mask": np.array([True]),
        }

    output = generate_teacher_frame(
        rows=frame, target_years=[1996, 1997], fit_predict=callback,
        selected_rf_config_hash="rf-hash", train_start_year=1995,
    )
    assert len(output) == 2
    assert output["available_mask"].all()
    assert not output.duplicated(["target_year", "source_idx", "destination_idx"]).any()


def test_teacher_generation_requires_historical_fit_rows():
    frame = __import__("pandas").DataFrame([
        {"year": 1996, "source_idx": 0, "destination_idx": 1, "feature_0": 1.0, "fitted_feature_eligible": True},
    ])
    with pytest.raises(ArtifactError, match="No eligible historical RF rows"):
        generate_teacher_frame(
            rows=frame, target_years=[1996], fit_predict=lambda *_: np.array([0.0]),
            selected_rf_config_hash="rf-hash", train_start_year=1995,
        )
