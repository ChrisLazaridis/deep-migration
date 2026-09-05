from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from Tuning import run_fusion_hpo, run_hpo


CLI_CASES = (
    pytest.param(
        run_hpo,
        ["random_forest", "run"],
        "random_forest",
        id="random_forest",
    ),
    pytest.param(
        run_fusion_hpo,
        ["run"],
        "fusion",
        id="fusion",
    ),
)


def _patch_cli_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    *,
    family: str,
    result: dict[str, Any],
) -> None:
    config = SimpleNamespace(data_root=Path("synthetic-data"), device="cpu")
    monkeypatch.setattr(module, "configured_experiment_config", lambda _: config)
    monkeypatch.setattr(module, "validate_frozen_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "resolve_device", lambda requested: {"requested": requested})
    monkeypatch.setattr(module, "OECDCutoffProvider", lambda _: object())
    if family == "fusion":
        monkeypatch.setattr(
            module,
            "validate_fusion_provider_payloads",
            lambda *args, **kwargs: None,
        )
    else:
        monkeypatch.setattr(
            module,
            "validate_provider_payloads",
            lambda *args, **kwargs: None,
        )
    monkeypatch.setattr(module, "run_canonical_hpo", lambda *args, **kwargs: result)


@pytest.mark.parametrize(("module", "argv", "family"), CLI_CASES)
def test_hpo_cli_serializes_structured_selection_result(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    module: Any,
    argv: list[str],
    family: str,
) -> None:
    result = {
        "selection": {
            "bootstrap_replicates": np.asarray(
                np.linspace(0.25, 1.25, 500), dtype=np.float64,
            ),
            "score": np.float64(1.25),
            "trial_number": np.int64(7),
            "accepted": np.bool_(True),
            "selection_path": Path("selection.json"),
        },
    }
    _patch_cli_dependencies(
        monkeypatch, module, family=family, result=result,
    )

    exit_code = module.main([*argv, "--config", "synthetic-config.json"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    decoded = json.loads(captured.out)
    selection = decoded["selection"]
    assert len(selection["bootstrap_replicates"]) == 500
    assert selection["bootstrap_replicates"][:2] == [
        0.25, pytest.approx(0.252004008016032),
    ]
    assert selection["bootstrap_replicates"][-1] == 1.25
    assert isinstance(selection["bootstrap_replicates"], list)
    assert type(selection["score"]) is float
    assert type(selection["trial_number"]) is int
    assert type(selection["accepted"]) is bool
    assert selection["selection_path"] == "selection.json"


@pytest.mark.parametrize(("module", "argv", "family"), CLI_CASES)
def test_hpo_cli_rejects_unsupported_result_types(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    module: Any,
    argv: list[str],
    family: str,
) -> None:
    class Unsupported:
        def __str__(self) -> str:
            return "must-not-be-used-as-a-fallback"

    _patch_cli_dependencies(
        monkeypatch,
        module,
        family=family,
        result={"unsupported": Unsupported()},
    )

    with pytest.raises(TypeError, match="Object is not JSON serializable: Unsupported"):
        module.main([*argv, "--config", "synthetic-config.json"])

    captured = capsys.readouterr()
    assert captured.out == ""
