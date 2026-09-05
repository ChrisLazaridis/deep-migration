"""Target-local Fusion fit entry point shared by rolling and final paths."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Comparison.contracts import KNOCKOUT_TOWERS
from Tuning.fusion import validate_fusion_parameters
from Training.fusion_trainer import FusionFitResult, FusionTrainer, save_fusion_checkpoint
from Training.providers import CutoffFeatureProvider, validate_provider_payload


def fit_fusion_unit(
    *,
    cutoff_year: int,
    selected_parent_condition_config: Mapping[str, Any],
    seed: int,
    condition: str,
    model_factory: Any,
    train_batches: Sequence[Mapping[str, Any]],
    validation_batches: Sequence[Mapping[str, Any]] | None = None,
    representation_knockout: str | None = None,
    tower_a_configuration: Mapping[str, Any] | None = None,
    tower_b_configuration: Mapping[str, Any] | None = None,
    tower_c_configuration: Mapping[str, Any] | None = None,
    causal_rf_teacher_data: Any | None = None,
    cutoff_provider: CutoffFeatureProvider | None = None,
    checkpoint_path: Path | str | None = None,
    target_year: int | None = None,
    post_burn_in_epochs: int | None = None,
    checkpoint_epochs: Sequence[int] = (),
    previous_outer_checkpoint: Any | None = None,
    device: str = "cpu",
    test_fixture: bool = False,
) -> FusionFitResult:
    """Fit one unit from scratch; no prior outer model/optimizer is accepted."""
    if previous_outer_checkpoint is not None:
        raise ArtifactError("Fusion target fits may not reuse an outer checkpoint.")
    if condition not in {"rolling", "rf_distill"}:
        raise ArtifactError("Unknown Fusion condition.")
    if condition == "rolling" and causal_rf_teacher_data is not None:
        raise ArtifactError("Rolling Fusion cannot receive RF teacher data.")
    if condition == "rf_distill" and causal_rf_teacher_data is None:
        raise ArtifactError("RF-distill Fusion requires causal RF teacher data.")
    if causal_rf_teacher_data is not None:
        if hasattr(causal_rf_teacher_data, "to_dict"):
            teacher_rows = causal_rf_teacher_data.to_dict(orient="records")
        elif isinstance(causal_rf_teacher_data, Mapping):
            teacher_rows = causal_rf_teacher_data.get("rows", ())
        else:
            teacher_rows = causal_rf_teacher_data
        for row in teacher_rows or ():
            if int(row["target_year"]) > int(cutoff_year):
                raise ArtifactError("RF teacher data exposes a target after the fit cutoff.")
            if int(row["fit_cutoff_year"]) >= int(row["target_year"]):
                raise ArtifactError("RF teacher row uses its target or future data.")
    if representation_knockout is not None and representation_knockout not in KNOCKOUT_TOWERS:
        raise ArtifactError("Unknown Fusion representation knockout.")
    if cutoff_provider is not None:
        validate_provider_payload(
            cutoff_provider,
            family="fusion",
            train_cutoff_year=int(cutoff_year),
            validation_year=int(target_year if target_year is not None else cutoff_year + 1),
            phase="final",
        )
    parameters = selected_parent_condition_config.get(
        "parameters", selected_parent_condition_config,
    )
    if not isinstance(parameters, Mapping):
        raise ArtifactError("Selected Fusion condition configuration lacks parameters.")
    parameters = validate_fusion_parameters(parameters)
    if post_burn_in_epochs is None:
        raise ArtifactError(
            "Production Fusion fitting requires a derived post-burn-in epoch budget."
        )
    if int(post_burn_in_epochs) == 1 and not test_fixture:
        raise ArtifactError(
            "post_burn_in_epochs=1 is restricted to explicitly marked test fixtures."
        )
    if tower_a_configuration is None or tower_b_configuration is None or tower_c_configuration is None:
        raise ArtifactError("Fresh Fusion fit requires selected Tower A/B/C configurations.")
    def model_factory_with_selected_towers(
        config: Mapping[str, Any], model_condition: str, knockout: str | None = None
    ):
        # Canonical factories must receive selected tower lineage and cutoff.
        # Internal TypeError is an implementation failure, never a reason to
        # retry with legacy scientific semantics.
        return model_factory(
            dict(config), model_condition, knockout,
            tower_a_configuration=dict(tower_a_configuration),
            tower_b_configuration=dict(tower_b_configuration),
            tower_c_configuration=dict(tower_c_configuration),
            cutoff_year=int(cutoff_year),
        )

    trainer = FusionTrainer(model_factory_with_selected_towers, device=device)
    result = trainer.fit(
        config=parameters,
        condition=condition,
        train_batches=train_batches,
        validation_batches=validation_batches,
        seed=int(seed),
        post_burn_in_epochs=int(post_burn_in_epochs),
        checkpoint_epochs=checkpoint_epochs,
        representation_knockout=representation_knockout,
    )
    if checkpoint_path is not None:
        checkpoint = result.checkpoint(
            target_year=target_year,
            cutoff_year=int(cutoff_year),
            selected_config_name=str(
                selected_parent_condition_config.get(
                    "selected_configuration_name", f"fusion_{condition}"
                )
            ),
            configuration=parameters,
        )
        save_fusion_checkpoint(checkpoint_path, checkpoint)
    return result
