"""Concrete load/forward-only adapters for every frozen Plan-3 model."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from Models.minakawa_core import MinakawaGGAESpec, MinakawaTorchGGAE
from Models.tower_a import ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork
from Scientific_Protocol.artifacts import ArtifactError, sha256_file
from Scientific_Protocol.final_config import FinalSelectedConfiguration
from Scientific_Protocol.model_io import (
    load_model,
    strict_load,
    strict_load_final_fusion_state,
)
from Scientific_Protocol.preprocessing import FittedPreprocessorBundle
from Training.final_trainers.fusion import (
    architecture_matched_fusion_initialization,
    build_fusion_model,
)
from Training.fusion_trainer import isolated_rng

from Comparison.features import (
    GM_BASE_COLUMNS,
    MINAKAWA_FAMILY_TO_VARIANT,
    build_gm_panel,
)
from Comparison.intake import ValidatedPlan3Inputs
from Comparison.io import joblib_load_checked
from Comparison.paths import ComparisonRunLayout

from .contracts import (
    AdapterCapability,
    ModelDescriptor,
    PredictionOutput,
    PredictionRequest,
    audit_adapter_surface,
)
from .deterministic_baselines import DeterministicBaselineAdapter
from .frozen_features import FrozenFeatureProvider


class RandomForestFrozenAdapter:
    def __init__(
        self,
        descriptor: ModelDescriptor,
        capability: AdapterCapability,
        checkpoint: Mapping[str, Any],
    ) -> None:
        self.descriptor = descriptor
        self.capability = capability
        if checkpoint.get("schema_version") != "scientific_random_forest_final_checkpoint_v1":
            raise ArtifactError("Random Forest checkpoint schema mismatch.")
        if checkpoint.get("feature_columns") != ["lag_log1p_flow"]:
            raise ArtifactError("Random Forest feature schema mismatch.")
        self._estimator = checkpoint["estimator"]
        audit_adapter_surface(self)

    def predict(self, request: PredictionRequest) -> PredictionOutput:
        previous = request.state_before[
            request.target_index - 1,
            request.source_indices,
            request.destination_indices,
        ]
        features = np.log1p(previous).reshape(-1, 1)
        prediction = self._estimator.predict(features)
        return PredictionOutput(
            pred_log=np.clip(np.asarray(prediction, dtype=np.float64), 0.0, 25.0),
            support_status=np.full(len(features), "fitted", dtype=object),
        )


class GMLargeFrozenAdapter:
    def __init__(
        self,
        descriptor: ModelDescriptor,
        capability: AdapterCapability,
        checkpoint: Mapping[str, Any],
    ) -> None:
        self.descriptor = descriptor
        self.capability = capability
        if checkpoint.get("schema_version") != "scientific_gm_large_final_checkpoint_v1":
            raise ArtifactError("GM-Large checkpoint schema mismatch.")
        if checkpoint.get("base_feature_columns") != list(GM_BASE_COLUMNS):
            raise ArtifactError("GM-Large base feature schema mismatch.")
        self._estimator = checkpoint["estimator"]
        self._design_columns = tuple(checkpoint["design_columns"])
        audit_adapter_surface(self)

    def predict(self, request: PredictionRequest) -> PredictionOutput:
        mask = np.zeros_like(self.capability.prediction_mask, dtype=bool)
        mask[request.source_indices, request.destination_indices] = True
        panel = build_gm_panel(
            node_labels=self.capability.node_labels,
            years=self.capability.calendar,
            target_indices=[request.target_index],
            pair_mask=mask,
            state_flow=request.state_before,
        )
        design = panel[list(GM_BASE_COLUMNS)].copy()
        design["period"] = panel["period"].astype(str)
        design = __import__("pandas").get_dummies(
            design, columns=["period"], dtype=float
        )
        design = design.reindex(columns=self._design_columns, fill_value=0.0)
        prediction = self._estimator.predict(design.to_numpy(dtype=float))
        return PredictionOutput(
            pred_log=np.clip(np.asarray(prediction, dtype=np.float64), 0.0, 25.0),
            support_status=np.full(len(panel), "fitted", dtype=object),
        )


class MinakawaFrozenAdapter:
    def __init__(
        self,
        descriptor: ModelDescriptor,
        capability: AdapterCapability,
        checkpoint: Mapping[str, Any],
        provider: FrozenFeatureProvider,
        *,
        device: torch.device,
    ) -> None:
        self.descriptor = descriptor
        self.capability = capability
        self._provider = provider
        self._device = device
        if checkpoint.get("schema_version") != "scientific_minakawa_final_checkpoint_v1":
            raise ArtifactError("Minakawa checkpoint schema mismatch.")
        specification = checkpoint["spec"]
        self._variant = str(checkpoint["variant"])
        spec = MinakawaGGAESpec(
            name=str(specification["name"]),
            encoder_layers=int(specification["encoder_layers"]),
            decoder=str(specification["decoder"]),
            embedding_dim=int(specification["embedding_dim"]),
            mlp_hidden_dim=int(specification["mlp_hidden_dim"]),
            lr=float(specification["lr"]),
            weight_decay=float(specification["weight_decay"]),
            dropout=float(specification["dropout"]),
            seed=int(specification["seed"]),
        )
        model = MinakawaTorchGGAE(
            int(checkpoint["node_dim"]), int(checkpoint["edge_dim"]), spec
        ).to(device)
        model.load_state_dict(checkpoint["state"], strict=True)
        model.eval()
        self._model = model
        audit_adapter_surface(self)

    def predict(self, request: PredictionRequest) -> PredictionOutput:
        node, edge = self._provider.minakawa_features(
            variant=self._variant,
            target_index=request.target_index,
            state_before=request.state_before,
        )
        prior = request.state_before[request.target_index - 1]
        graph_rows, graph_columns = np.where(
            (prior > 0) & self.capability.graph_structure_mask
        )
        if len(graph_rows) == 0:
            graph_rows, graph_columns = np.where(
                self.capability.graph_structure_mask
            )
        if len(graph_rows) == 0:
            raise ArtifactError("Frozen Minakawa graph has no structural edges.")
        pair = torch.as_tensor(
            np.stack([request.source_indices, request.destination_indices]),
            dtype=torch.long,
            device=self._device,
        )
        with torch.no_grad():
            encoded = self._model.encode(
                torch.as_tensor(node, dtype=torch.float32, device=self._device),
                torch.as_tensor(
                    np.stack([graph_rows, graph_columns]),
                    dtype=torch.long,
                    device=self._device,
                ),
            )
            prediction = self._model.decode(
                encoded,
                pair,
                torch.as_tensor(
                    edge[
                        request.source_indices,
                        request.destination_indices,
                    ],
                    dtype=torch.float32,
                    device=self._device,
                ),
            )
        return PredictionOutput(
            pred_log=np.clip(
                prediction.detach().cpu().numpy().astype(np.float64),
                0.0,
                25.0,
            )
        )


class FusionFrozenAdapter:
    """Score frozen Fusion checkpoints with their active concat topology.

    Attributes:
        descriptor: Registry record for this fitted condition and seed.
        capability: Forecast universe and graph structure for inference.
        _model: Strictly reconstructed concatenation Fusion model.
        _provider: Target-free source of active tower batch inputs.
        _device: Device used by the frozen model and prepared batches.
        _batch_size: Maximum inference rows passed through the model at once.
    """

    def __init__(
        self,
        descriptor: ModelDescriptor,
        capability: AdapterCapability,
        model: Any,
        provider: FrozenFeatureProvider,
        *,
        device: torch.device,
        batch_size: int = 4096,
    ) -> None:
        self.descriptor = descriptor
        self.capability = capability
        self._model = model.eval()
        self._provider = provider
        self._device = device
        self._batch_size = int(batch_size)
        if self._batch_size < 2:
            raise ArtifactError("Fusion inference batch size must be at least two.")
        audit_adapter_surface(self)

    def predict(self, request: PredictionRequest) -> PredictionOutput:
        """Return log-flow predictions and reference/residual diagnostics.

        Args:
            request: Causal target-year query, indices in source/destination order.

        Returns:
            Prediction output with log flow, [num_pairs], plus references and
            residual predictions of the same shape.
        """
        values: list[np.ndarray] = []
        references: list[np.ndarray] = []
        residuals: list[np.ndarray] = []
        count = len(request.source_indices)
        with torch.no_grad():
            for start in range(0, count, self._batch_size):
                stop = min(count, start + self._batch_size)
                batch, reference = self._provider.fusion_batch(
                    model=self._model,
                    target_index=request.target_index,
                    source_indices=request.source_indices[start:stop],
                    destination_indices=request.destination_indices[start:stop],
                    state_before=request.state_before,
                    device=self._device,
                )
                residual, _ = self._model(batch)
                residual_values = residual.reshape(-1).detach().cpu().numpy()  # [batch_pairs]
                residuals.append(residual_values.astype(np.float64))
                references.append(reference.astype(np.float64))
                values.append(reference + residual_values)
        prediction = np.concatenate(values)  # [num_pairs]
        reference = np.concatenate(references)  # [num_pairs]
        residual = np.concatenate(residuals)  # [num_pairs]
        return PredictionOutput(
            pred_log=prediction.astype(np.float64),
            reference_log=reference,
            predicted_residual=residual,
        )


class FrozenAdapterFactory:
    """Load one validated registry model at a time; never receives test artifacts."""

    def __init__(
        self,
        *,
        intake: ValidatedPlan3Inputs,
        comparison_layout: ComparisonRunLayout,
        capability: AdapterCapability,
        historical_features: Any,
        provider: FrozenFeatureProvider,
        device: str,
    ) -> None:
        self.intake = intake
        self.comparison_layout = comparison_layout
        self.capability = capability
        self.historical_features = historical_features
        self.provider = provider
        self.device = torch.device(device)
        self._bundle_cache: dict[int, Mapping[str, Any]] = {}

    def _materialized_bundle(self, seed: int) -> Mapping[str, Any]:
        if seed in self._bundle_cache:
            return self._bundle_cache[seed]
        bundle = self.intake.tower_bundles[seed]
        states: dict[str, Mapping[str, Any]] = {}
        configs: dict[str, Mapping[str, Any]] = {}
        for family in ("tower_a", "tower_b", "tower_c"):
            record = bundle["tower_records"][family]
            checkpoint = self.intake.plan2_layout.owned_weights_path(
                record["checkpoint_path"]
            )
            parameters = self.intake.tower_selected[family].parameters
            if family == "tower_a":
                snapshot = self.historical_features.tower_a_snapshots[0]
                model = ResidualGATEncoder(
                    int(snapshot.x.shape[1]),
                    int(parameters["hidden_dim"]),
                    int(parameters["output_dim"]),
                    num_layers=int(parameters["layers"]),
                    heads=int(parameters["gat_heads"]),
                    dropout=float(parameters["dropout"]),
                    alpha=float(parameters["residual_alpha"]),
                    edge_dim=int(snapshot.edge_attr.shape[1]),
                    device="cpu",
                )
            elif family == "tower_b":
                model = NodeExpertNetwork(
                    self.historical_features.tower_b["x_econ"].shape[-1],
                    self.historical_features.tower_b["x_conf"].shape[-1],
                    self.historical_features.tower_b["x_soc"].shape[-1],
                    hidden_econ=int(parameters["economic_hidden_dim"]),
                    hidden_conf=int(parameters["conflict_hidden_dim"]),
                    hidden_soc=int(parameters["social_hidden_dim"]),
                    dropout=float(parameters["dropout"]),
                )
            else:
                model = EdgeExpertNetwork(
                    self.historical_features.tower_c_static.shape[-1],
                    self.historical_features.tower_c_dynamic.shape[-1],
                    int(parameters["hidden_dim"]),
                    int(parameters["sequence_length"]),
                    dropout=float(parameters["dropout"]),
                )
            strict_load(model, checkpoint, expected_hash=record["checkpoint_sha256"])
            states[family] = load_model(checkpoint)
            configs[family] = dict(parameters)
        result = {
            "bundle_hash": bundle["bundle_hash"],
            "seed": seed,
            "states": states,
            "configs": configs,
            "tower_records": bundle["tower_records"],
        }
        self._bundle_cache[seed] = result
        return result

    def _checkpoint_path(self, descriptor: ModelDescriptor) -> Path:
        entry = descriptor.entry
        if entry["artifact_owner"] == "plan2":
            path = self.intake.plan2_layout.owned_weights_path(
                entry["checkpoint_path"]
            )
        else:
            path = self.comparison_layout.owned_weight(entry["checkpoint_path"])
        if sha256_file(path) != descriptor.checkpoint_sha256:
            raise ArtifactError("Frozen adapter checkpoint hash mismatch.")
        return path

    def create(self, descriptor: ModelDescriptor) -> Any:
        """Construct an inference adapter and strictly load its frozen state.

        Args:
            descriptor: Registry-backed model and checkpoint identity.

        Returns:
            Family-specific adapter ready for prediction.

        Raises:
            ArtifactError: If the checkpoint or architecture does not match.
        """
        if descriptor.artifact_kind == "deterministic_rule_spec":
            return DeterministicBaselineAdapter(descriptor, self.capability)
        if descriptor.artifact_kind != "learned_checkpoint":
            raise ArtifactError("Frozen adapter descriptor has an unknown artifact kind.")
        checkpoint_path = self._checkpoint_path(descriptor)
        if descriptor.family == "random_forest":
            checkpoint = joblib_load_checked(
                checkpoint_path, descriptor.checkpoint_sha256
            )
            return RandomForestFrozenAdapter(
                descriptor, self.capability, checkpoint
            )
        if descriptor.family == "gm_large":
            checkpoint = joblib_load_checked(
                checkpoint_path, descriptor.checkpoint_sha256
            )
            return GMLargeFrozenAdapter(descriptor, self.capability, checkpoint)
        if descriptor.family in MINAKAWA_FAMILY_TO_VARIANT:
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=False
            )
            return MinakawaFrozenAdapter(
                descriptor,
                self.capability,
                checkpoint,
                self.provider,
                device=self.device,
            )
        if descriptor.family != "fusion":
            raise ArtifactError(f"No frozen adapter for {descriptor.family}.")
        seed = int(descriptor.seed)
        entry = descriptor.entry
        parent = str(entry.get("parent_condition", descriptor.condition))
        knockout = entry.get("representation_knockout_component")
        bundle = self._materialized_bundle(seed)
        with isolated_rng(
            seed, require_cuda_workspace=self.device.type == "cuda",
        ):
            model = build_fusion_model(
                selected=self.intake.fusion_selected,
                features=self.historical_features,
                tower_bundle=bundle,
                condition=parent,
                device=self.device,
                representation_knockout=knockout,
            )
            effective_initialization = architecture_matched_fusion_initialization(
                model=model,
                initialization=self.intake.initializations[seed],
                tower_bundle=bundle,
                seed=seed,
                representation_knockout=knockout,
            )
        checkpoint = load_model(checkpoint_path)
        strict_load_final_fusion_state(
            model,
            checkpoint,
            initialization=effective_initialization,
            tower_bundle=bundle,
            condition=parent,
            seed=seed,
            shared_config_hash=self.intake.fusion_selected.selected_parameters_hash,
        )
        return FusionFrozenAdapter(
            descriptor,
            self.capability,
            model,
            self.provider,
            device=self.device,
        )


def load_minakawa_preprocessors(
    comparison_feature_manifest: Path,
    *,
    expected_sha256: str,
    expected_feature_hash: str,
) -> dict[str, FittedPreprocessorBundle]:
    if (
        not comparison_feature_manifest.is_file()
        or sha256_file(comparison_feature_manifest) != expected_sha256
    ):
        raise ArtifactError("Comparison feature-manifest hash mismatch.")
    try:
        payload = json.loads(
            comparison_feature_manifest.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Malformed comparison feature manifest: {exc}") from exc
    if (
        payload.get("schema_version")
        != "scientific_comparison_feature_bundle_v1"
        or payload.get("feature_hash") != expected_feature_hash
        or payload.get("cutoff_year") != 2018
        or payload.get("production_eligible") is not True
        or payload.get("evaluation_eligible") is not True
        or payload.get("test_fixture") is True
        or payload.get("outer_test_accessed") is not False
    ):
        raise ArtifactError("Comparison feature manifest is not frozen production input.")
    values = payload.get("preprocessors")
    expected_names = {
        "minakawa_mlp_rich_node",
        "minakawa_mlp_rich_edge",
    }
    if not isinstance(values, Mapping) or set(values) != expected_names:
        raise ArtifactError("Comparison feature manifest lacks preprocessors.")
    preprocessors = {
        str(name): FittedPreprocessorBundle.from_dict(value)
        for name, value in values.items()
    }
    if any(
        not value.fit_years or max(value.fit_years) > 2018
        for value in preprocessors.values()
    ):
        raise ArtifactError("Comparison preprocessor includes post-2018 fit years.")
    return preprocessors
