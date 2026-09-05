from __future__ import annotations

from pathlib import Path

from Comparison.contracts import FINAL_SEEDS, KNOCKOUT_TOWERS, PARENT_FUSION_CONDITIONS
from Evaluation.rolling import DETERMINISTIC_BASELINES
from Evaluation.registry import validate_evaluation_registry
from Evaluation.run_plan3_smoke import run_smoke
from Evaluation.paths import EvaluationRunLayout


def test_bounded_end_to_end_fixture_pipeline(tmp_path: Path):
    result = run_smoke(tmp_path)
    layout = EvaluationRunLayout.from_root(
        results_root=tmp_path, evaluation_run_id="plan3_bounded_fixture"
    )
    registry = validate_evaluation_registry(
        layout, production=False, require_files=True
    )
    assert result["bounded_model_count"] == (
        len(FINAL_SEEDS) + 1
        + len(PARENT_FUSION_CONDITIONS) * (1 + len(KNOCKOUT_TOWERS))
        + len(DETERMINISTIC_BASELINES)
    )
    assert result["deterministic_baseline_count"] == 8
    assert result["synthetic_prediction_years"] == [2101, 2102, 2103]
    assert result["outer_test_2019_2023_accessed"] is False
    assert result["production_eligible"] is False
    assert result["evaluation_eligible"] is False
    assert result["test_fixture"] is True
    assert not layout.final_completion.exists()
    assert registry["completion_status"] == "fixture_completed"
    assert set(registry["plot_artifacts"]) == {
        "per_year_log_rmse.png",
        "principal_model_comparison.png",
        "representation_knockout_deltas.png",
    }
