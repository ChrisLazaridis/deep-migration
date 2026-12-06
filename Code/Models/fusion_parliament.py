"""
fusion_parliament.py
-----------------------
The "Parliament of Models" Fusion Architecture for Temporal Migration Network Prediction.
Key Features:
1. Three distinct towers (A, B, C) for different data modalities.
2. Active normalized tower outputs concatenate in A/B/C order.
3. Prediction heads append the four-slot rolling reference.
4. Explicit TowerStateBundle construction with no global checkpoint fallback.
"""

import math
from dataclasses import dataclass, field
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from project_paths import fusion_variant_spec
from Evaluation.flow import canonical_log_to_flow
from Comparison.contracts import KNOCKOUT_TOWERS

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

from Models.tower_a import ResidualGATEncoder
from Models.tower_b import NodeExpertNetwork
from Models.tower_c import EdgeExpertNetwork

def rolling_log_reference_from_state(
    state_flow: np.ndarray,
    target_idx: int,
    window: int = 5,
) -> np.ndarray:
    """Return the causal prior-window mean in log-flow space.

    ``state_flow`` is the model-private finite state owned by
    :class:`Temporal_Evaluation.SequentialState`.  It contains no target-year
    truth at prediction time, while prior test years contain either their
    directly observed B.1 values or this model's recursive predictions.  This
    is intentionally distinct from ``Targets['rolling_mean']``, which is only
    valid for directly observed training samples.
    """
    state = np.asarray(state_flow, dtype=np.float64)
    if state.ndim != 3:
        raise ValueError("Rolling reference state must have shape (T, N, N).")
    if window <= 0 or target_idx < window or target_idx > state.shape[0]:
        raise ValueError("Target index does not have the requested rolling history.")
    history = state[target_idx - window:target_idx]
    if not np.all(np.isfinite(history)) or np.any(history < 0.0):
        raise AssertionError("Rolling reference requires finite non-negative state flows.")
    return np.log1p(history).mean(axis=0).astype(np.float32, copy=False)


def fusion_objective_targets(
    pred_residual: torch.Tensor,
    target_residual: torch.Tensor,
    log_flow_true: torch.Tensor,
    reference_log: torch.Tensor,
    previous_log: torch.Tensor,
    *,
    variant: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct distinct auxiliary and annual-surge objectives.

    Every Fusion variant predicts a residual relative to its declared
    reference.  The auxiliary head always predicts absolute log flow, while
    surge supervision always uses year-over-year log change so it remains
    aligned with evaluation semantics.
    """
    fusion_variant_spec(variant)
    reconstructed_pred_log = reference_log + pred_residual
    reconstructed_true_log = reference_log + target_residual
    return (
        log_flow_true,
        reconstructed_pred_log - previous_log,
        reconstructed_true_log - previous_log,
    )


def fusion_reference_and_prob_features(
    variant: str,
    *,
    rolling_reference_log: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return rolling residual anchor and shape-stable four-slot head input."""
    fusion_variant_spec(variant)
    reference = torch.as_tensor(rolling_reference_log, dtype=torch.float32)
    return reference, torch.stack(
        [reference, torch.zeros_like(reference), reference, reference], dim=-1,
    )


def build_rf_teacher_residuals(
    rf_teacher_log: np.ndarray,
    rolling_reference_log: np.ndarray,
    rf_generated_mask: np.ndarray,
    rf_fitted_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build RF residual targets without turning unavailable cells into zero.

    A teacher cell is usable only when it was both emitted and genuinely fitted.
    Unavailable residuals remain ``NaN`` and can only be consumed through the
    accompanying availability mask.
    """
    teacher = np.asarray(rf_teacher_log, dtype=np.float32)
    reference = np.asarray(rolling_reference_log, dtype=np.float32)
    generated = np.asarray(rf_generated_mask, dtype=bool)
    fitted = np.asarray(rf_fitted_mask, dtype=bool)
    if not (teacher.shape == reference.shape == generated.shape == fitted.shape):
        raise ValueError("RF teacher tensor, reference tensor, and masks must share a shape.")
    if np.any(fitted & ~generated):
        raise AssertionError("An RF fitted teacher cell must also be marked generated.")

    available = generated & fitted
    if not np.all(np.isfinite(teacher[available])):
        raise AssertionError("Available RF teacher predictions must be finite.")
    if not np.all(np.isfinite(reference[available])):
        raise AssertionError("Available RF teacher references must be finite.")

    residual = np.full(teacher.shape, np.nan, dtype=np.float32)
    residual[available] = teacher[available] - reference[available]
    return residual, available


def masked_rf_distillation_loss(
    pred_residual: torch.Tensor,
    teacher_residual: torch.Tensor,
    teacher_available: torch.Tensor,
    *,
    kd_lambda: float,
) -> torch.Tensor | None:
    """SmoothL1 RF distillation on real teacher cells only."""
    pred = pred_residual.reshape(-1)
    teacher = teacher_residual.reshape(-1)
    available = teacher_available.reshape(-1).to(dtype=torch.bool)
    if not (pred.numel() == teacher.numel() == available.numel()):
        raise ValueError("RF KD predictions, targets, and mask must have equal lengths.")
    if not bool(available.any()):
        return None
    selected_teacher = teacher[available]
    if not torch.isfinite(selected_teacher).all():
        raise AssertionError("RF KD selected an unavailable or non-finite teacher target.")
    return float(kd_lambda) * F.smooth_l1_loss(pred[available], selected_teacher)


@dataclass
class ValidationMetricAccumulator:
    """Globally aggregated, batch-partition-invariant Fusion validation metrics."""

    surge_threshold: float = 0.35
    absolute_log_error_sum: float = 0.0
    squared_log_error_sum: float = 0.0
    sample_count: int = 0
    cpc_overlap_values: list[float] = field(default_factory=list)
    cpc_true_flow_values: list[float] = field(default_factory=list)
    cpc_pred_flow_values: list[float] = field(default_factory=list)
    surge_true_positive: int = 0
    surge_false_positive: int = 0
    surge_false_negative: int = 0

    def update(
        self,
        pred_residual: torch.Tensor,
        reference_log: torch.Tensor,
        true_log: torch.Tensor,
        previous_log: torch.Tensor,
    ) -> None:
        pred_log = (reference_log.reshape(-1) + pred_residual.reshape(-1)).detach()
        target_log = true_log.reshape(-1).detach()
        previous = previous_log.reshape(-1).detach()
        if not (pred_log.numel() == target_log.numel() == previous.numel()):
            raise ValueError("Validation tensors must have matching flattened lengths.")
        if not (torch.isfinite(pred_log).all() and torch.isfinite(target_log).all()):
            raise AssertionError("Validation selection metric received non-finite log flows.")

        error = (pred_log - target_log).to(dtype=torch.float64)
        self.absolute_log_error_sum += float(torch.abs(error).sum().item())
        self.squared_log_error_sum += float(torch.square(error).sum().item())
        self.sample_count += int(error.numel())

        pred_flow = torch.as_tensor(
            canonical_log_to_flow(
                pred_log.detach().cpu().numpy(), context="Fusion validation diagnostics"
            ),
            device=pred_log.device, dtype=torch.float64,
        )
        true_flow = torch.as_tensor(
            canonical_log_to_flow(
                target_log.detach().cpu().numpy(), context="Fusion validation truth diagnostics"
            ),
            device=target_log.device, dtype=torch.float64,
        )
        self.cpc_overlap_values.extend(
            np.minimum(
                true_flow.detach().cpu().numpy(), pred_flow.detach().cpu().numpy()
            ).tolist()
        )
        self.cpc_true_flow_values.extend(true_flow.detach().cpu().numpy().tolist())
        self.cpc_pred_flow_values.extend(pred_flow.detach().cpu().numpy().tolist())

        true_surge = (target_log - previous > self.surge_threshold)
        pred_surge = (pred_log - previous > self.surge_threshold)
        self.surge_true_positive += int((true_surge & pred_surge).sum().item())
        self.surge_false_positive += int((~true_surge & pred_surge).sum().item())
        self.surge_false_negative += int((true_surge & ~pred_surge).sum().item())

    def as_dict(self) -> dict[str, float]:
        if self.sample_count <= 0:
            raise ValueError("Validation selection requires at least one supervised sample.")
        selection_log_mae = self.absolute_log_error_sum / self.sample_count
        log_rmse = float(np.sqrt(self.squared_log_error_sum / self.sample_count))
        precision_denominator = self.surge_true_positive + self.surge_false_positive
        recall_denominator = self.surge_true_positive + self.surge_false_negative
        precision = self.surge_true_positive / precision_denominator if precision_denominator else 0.0
        recall = self.surge_true_positive / recall_denominator if recall_denominator else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        cpc_overlap_sum = math.fsum(self.cpc_overlap_values)
        cpc_true_flow_sum = math.fsum(self.cpc_true_flow_values)
        cpc_pred_flow_sum = math.fsum(self.cpc_pred_flow_values)
        cpc_denominator = cpc_true_flow_sum + cpc_pred_flow_sum
        cpc = 2.0 * cpc_overlap_sum / cpc_denominator if cpc_denominator else 0.0
        return {
            "selection_log_mae": selection_log_mae,
            "val_log_rmse": log_rmse,
            "val_surge_precision": precision,
            "val_surge_recall": recall,
            "val_surge_f1": f1,
            "val_cpc": cpc,
            "validation_samples": float(self.sample_count),
        }


class ConcatFusionNet(nn.Module):
    """Predict flow changes from active normalized tower concatenation.

    The model registers only the towers retained by ``representation_knockout``.
    Their normalized representations join in A/B/C order, then four rolling
    reference features are appended before the raw and optional auxiliary heads.

    Attributes:
        active_towers: Registered tower names, ordered A/B/C.
        tower_dims: Representation width for each active tower.
        total_raw: Sum of active representation widths.
        head_input_dim: Head input width, ``total_raw + 4``.
        use_auxiliary_mse: Whether the auxiliary absolute-flow head exists.
        representation_knockout: Tower B/C excluded from this model, if any.
    """

    def __init__(
        self,
        factory_data,
        device,
        head_layers=[128, 64],
        head_dropout=0.3,
        init_weight=0.01,
        init_bias=0.0,
        variant="rolling",
        use_auxiliary_mse=True,
        *,
        tower_initialization=None,
        tower_bundle=None,
        representation_knockout=None,
        allow_detached_tower_a: bool = False,
    ):
        """Build active towers with plain concatenation and two prediction heads.

        Args:
            factory_data: Feature bundle used to infer widths. Tower A has graph
                node features [nodes, features] and edge attributes
                [edges, edge_features]; Tower B histories are [nodes, sequence,
                features]; Tower C feature arrays end in their feature width.
            device: Device on which Tower A's graph encoder is initialized.
            head_layers: Hidden widths used by both heads.
            head_dropout: Dropout probability used by both heads.
            init_weight: Final-layer constant; zero selects Xavier initialization.
            init_bias: Retained legacy constructor value; output bias is initialized
                from the existing normal distribution.
            variant: Training condition, ``rolling`` or ``rf_distill``.
            use_auxiliary_mse: Whether to build the auxiliary log-flow head.
            tower_initialization: Selected states for towers included in the model.
            tower_bundle: Legacy initialization bundle accepted by fixture builders.
            representation_knockout: Tower B or C omitted from this model.
            allow_detached_tower_a: Whether legacy validation rows may use cached A.

        Attributes:
            active_towers: Tower names retained in A/B/C order.
            tower_dims: Width of each retained raw representation.
            total_raw: Total width of all retained representations.
            head_input_dim: Concatenated representation width plus four references.

        Raises:
            ValueError: If the variant, initialization or knockout is invalid.
        """
        super().__init__()
        self.variant = variant
        fusion_variant_spec(variant)
        self.use_auxiliary_mse = use_auxiliary_mse
        if representation_knockout is not None and representation_knockout not in KNOCKOUT_TOWERS:
            raise ValueError(
                "representation_knockout must be none, tower_b, or tower_c."
            )
        self.representation_knockout = representation_knockout
        # Only the retained legacy fixture builder may opt into its serialized
        # row format. Canonical construction keeps stale-cache rejection strict.
        self.allow_detached_tower_a = bool(allow_detached_tower_a)
        self.explicit_tower_bundle_hash = None
        self._last_representation_knockout_diagnostic_tensors = None
        if tower_initialization is not None and tower_bundle is not None:
            raise ValueError("Fusion received both structural and legacy Tower initialization.")
        if tower_initialization is None and tower_bundle is not None:
            # Historical fixtures may still pass the old shape. Canonical
            # runners never use this compatibility conversion.
            self.explicit_tower_bundle_hash = tower_bundle.get("bundle_hash")
            from Training.tower_initialization import TowerInitialization
            tower_initialization = TowerInitialization.from_legacy_bundle(tower_bundle)
        if tower_initialization is None:
            raise ValueError("Scientific Fusion requires explicit TowerInitialization.")
        from Training.tower_initialization import validate_tower_initialization
        validate_tower_initialization(tower_initialization)
        self.active_towers = tuple(
            family for family in ("tower_a", "tower_b", "tower_c")
            if family != representation_knockout
        )
        if not set(self.active_towers) <= set(tower_initialization.active_towers):
            raise ValueError("TowerInitialization lacks an active Fusion tower.")

        # 1. Load only modules whose outputs belong to this model.
        dim_a_in = factory_data['Tower_A'][0].x.shape[1]
        edge_dim_a = factory_data['Tower_A'][0].edge_attr.shape[1]
        tower_configs = tower_initialization.selected_configurations
        config_a = dict(tower_configs["tower_a"])
        config_b = dict(tower_configs["tower_b"]) if "tower_b" in self.active_towers else None
        config_c = dict(tower_configs["tower_c"]) if "tower_c" in self.active_towers else None
        required = {
            "tower_a": {
                "hidden_dim", "output_dim", "gat_heads", "layers", "dropout",
                "residual_alpha",
            },
            "tower_b": {
                "economic_hidden_dim", "conflict_hidden_dim",
                "social_hidden_dim", "sequence_length", "dropout",
            },
            "tower_c": {
                "hidden_dim", "sequence_length", "dropout",
            },
        }
        configs = {"tower_a": config_a}
        if config_b is not None:
            configs["tower_b"] = config_b
        if config_c is not None:
            configs["tower_c"] = config_c
        for family, config in configs.items():
            missing = required[family] - set(config)
            if missing:
                raise ValueError(
                    f"Explicit {family} configuration lacks {sorted(missing)}."
                )
        a_hidden = int(config_a["hidden_dim"])
        a_out = int(config_a["output_dim"])
        a_heads = int(config_a["gat_heads"])
        a_layers = int(config_a["layers"])
        self.tower_a = ResidualGATEncoder(
            dim_a_in, a_hidden, a_out, num_layers=a_layers, heads=a_heads,
            dropout=float(config_a["dropout"]),
            alpha=float(config_a["residual_alpha"]),
            edge_dim=edge_dim_a,
            device=device,
        )
        self.tower_a.load_state_dict(tower_initialization.state_dicts["tower_a"], strict=True)

        if config_b is not None:
            dims_b = factory_data['Tower_B']
            b_econ = int(config_b["economic_hidden_dim"])
            b_conf = int(config_b["conflict_hidden_dim"])
            b_soc = int(config_b["social_hidden_dim"])
            self.tower_b = NodeExpertNetwork(
                dims_b['x_econ'].shape[2], dims_b['x_conf'].shape[2], dims_b['x_soc'].shape[2],
                b_econ, b_conf, b_soc,
                dropout=float(config_b["dropout"]),
            )
            self.tower_b.load_state_dict(tower_initialization.state_dicts["tower_b"], strict=True)

        if config_c is not None:
            c_static = int(factory_data["Tower_C"]["c_static"].shape[-1])
            c_dynamic = int(factory_data["Tower_C"]["c_dynamic"].shape[-1])
            c_hidden = int(config_c["hidden_dim"])
            c_seq = int(config_c["sequence_length"])
            self.tower_c = EdgeExpertNetwork(
                c_static, c_dynamic, c_hidden, c_seq,
                dropout=float(config_c["dropout"]),
            )
            self.tower_c.load_state_dict(tower_initialization.state_dicts["tower_c"], strict=True)
        self.tower_sequence_lengths = {
            family: int(configs[family]["sequence_length"])
            for family in ("tower_b", "tower_c") if family in configs
        }
        self.tower_initialization_schema = tower_initialization.schema_version

        # 2. Size boundaries from the surviving representation set.
        dim_a_raw = a_out * 4
        self.tower_dims = {"tower_a": dim_a_raw}
        if config_b is not None:
            self.tower_dims["tower_b"] = (b_econ + b_conf + b_soc) * 4
        if config_c is not None:
            self.tower_dims["tower_c"] = c_hidden
        self.total_raw = sum(self.tower_dims.values())

        # 3. Normalize only representations that exist in this fit.
        self.fusion_norm_a = nn.LayerNorm(dim_a_raw, elementwise_affine=True)
        if config_b is not None:
            self.fusion_norm_b = nn.LayerNorm(self.tower_dims["tower_b"], elementwise_affine=True)
        if config_c is not None:
            self.fusion_norm_c = nn.LayerNorm(self.tower_dims["tower_c"], elementwise_affine=True)

        # 4. Concatenate every active normalized representation in stable A/B/C order.
        self.head_input_dim = self.total_raw + 4

        head_modules = []
        curr_dim = self.head_input_dim
        for h_dim in head_layers:
            head_modules.extend([
                nn.Linear(curr_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(head_dropout)
            ])
            curr_dim = h_dim
        head_modules.append(nn.Linear(curr_dim, 1))
        self.head = nn.Sequential(*head_modules)

        # Initialize the output layer without changing the configured head shape.
        if init_weight == 0.0:
            nn.init.xavier_uniform_(self.head[-1].weight, gain=1.0)  # ← change from 0.01
        else:
            nn.init.constant_(self.head[-1].weight, init_weight)
        nn.init.normal_(self.head[-1].bias, mean=0.0, std=0.1)

        # 5. Keep the optional absolute-flow head on the same representation.
        if self.use_auxiliary_mse:
            aux_modules = []
            curr_dim = self.head_input_dim
            for h_dim in head_layers:
                aux_modules.extend([
                    nn.Linear(curr_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.ReLU(),
                    nn.Dropout(head_dropout)
                ])
                curr_dim = h_dim
            aux_modules.append(nn.Linear(curr_dim, 1))
            self.auxiliary_head = nn.Sequential(*aux_modules)

            # Init Auxiliary Head similarly
            if init_weight == 0.0:
                nn.init.xavier_uniform_(self.auxiliary_head[-1].weight, gain=1.0)
            else:
                nn.init.constant_(self.auxiliary_head[-1].weight, init_weight)
            nn.init.normal_(self.auxiliary_head[-1].bias, mean=0.0, std=0.1)

    @property
    def fusion_state_components(self) -> tuple[str, ...]:
        """Return the active modules included in this model's checkpoint."""
        names = [
            *self.active_towers,
            *(f"fusion_norm_{family[-1]}" for family in self.active_towers),
        ]
        names.append("head")
        if self.use_auxiliary_mse:
            names.append("auxiliary_head")
        return tuple(names)

    def _tower_representations(self, batch_data):
        """Return one raw representation per active Tower A/B/C module.

        Args:
            batch_data: Live graph, node-history and edge-history inputs. Pair
                indices have shape [batch_size], and feature values retain
                their model-specific trailing dimensions.

        Returns:
            Mapping from each active tower name to its tensor, [batch_size,
            tower_width], float32 on the model device.

        Raises:
            ValueError: If required live Tower A graph inputs are missing.
        """
        # 1. Encode source/destination graph nodes once per required snapshot.
        representations: dict[str, torch.Tensor] = {}
        if {
            "tower_a_snapshots", "tower_a_snapshot_index",
            "tower_a_source_index", "tower_a_destination_index",
        } <= set(batch_data):
            # A training minibatch can span several graph snapshots.  Each
            # required snapshot is evaluated once, without detaching.  Row
            # gathers stay on the embedding device and preserve input order.
            snapshots = batch_data["tower_a_snapshots"]
            snapshot_ids = torch.as_tensor(
                batch_data["tower_a_snapshot_index"], dtype=torch.long,
            )  # [batch_size]
            if snapshot_ids.ndim != 1:
                raise ValueError("tower_a_snapshot_index must be one-dimensional.")
            required_snapshot_ids = torch.unique(
                snapshot_ids, sorted=True,
            ).detach().cpu().tolist()
            embeddings = []
            for snapshot_id in required_snapshot_ids:
                snapshot = snapshots[int(snapshot_id)]
                if isinstance(snapshot, Mapping):
                    x = snapshot["x"]
                    edge_index = snapshot["edge_index"]
                    edge_attr = snapshot["edge_attr"]
                else:
                    x = snapshot.x
                    edge_index = snapshot.edge_index
                    edge_attr = snapshot.edge_attr
                embeddings.append(self.tower_a(x, edge_index, edge_attr))
            gather_device = embeddings[0].device
            snapshot_ids = snapshot_ids.to(device=gather_device)
            source_indices = torch.as_tensor(
                batch_data["tower_a_source_index"],
                dtype=torch.long,
                device=gather_device,
            )
            destination_indices = torch.as_tensor(
                batch_data["tower_a_destination_index"],
                dtype=torch.long,
                device=gather_device,
            )
            embedding_rows = torch.as_tensor(
                [int(embedding.shape[0]) for embedding in embeddings],
                dtype=torch.long,
                device=gather_device,
            )
            offsets = torch.cat([
                torch.zeros(1, dtype=torch.long, device=gather_device),
                torch.cumsum(embedding_rows[:-1], dim=0),
            ])
            flattened_embeddings = torch.cat(embeddings, dim=0)  # [sum_nodes, tower_a_width]
            slot_by_snapshot = torch.full(
                (len(snapshots),), -1, dtype=torch.long, device=gather_device,
            )
            slot_by_snapshot[torch.as_tensor(
                required_snapshot_ids, dtype=torch.long, device=gather_device,
            )] = torch.arange(
                len(required_snapshot_ids), dtype=torch.long, device=gather_device,
            )
            row_offsets = offsets.index_select(
                0, slot_by_snapshot.index_select(0, snapshot_ids),
            )
            za_s = flattened_embeddings.index_select(0, row_offsets + source_indices)  # [batch_size, tower_a_width]
            za_d = flattened_embeddings.index_select(0, row_offsets + destination_indices)  # [batch_size, tower_a_width]
        elif {
            "tower_a_x", "tower_a_edge_index", "tower_a_edge_attr",
            "tower_a_source_index", "tower_a_destination_index",
        } <= set(batch_data):
            embedding = self.tower_a(
                batch_data["tower_a_x"], batch_data["tower_a_edge_index"],
                batch_data["tower_a_edge_attr"],
            )
            za_s = embedding[batch_data["tower_a_source_index"]]
            za_d = embedding[batch_data["tower_a_destination_index"]]
        elif self.allow_detached_tower_a and {
            "z_a_src", "z_a_dst",
        } <= set(batch_data):
            za_s = batch_data["z_a_src"]
            za_d = batch_data["z_a_dst"]
        else:
            raise ValueError(
                "Fusion requires live Tower-A graph inputs; detached z_a caches "
                "cannot be scored as the fitted model."
            )
        representations["tower_a"] = torch.cat(
            [za_s, za_d, za_d - za_s, za_d * za_s], dim=1,
        )  # [batch_size, 4 * tower_a_width]

        # 2. Run only the B/C experts retained by the knockout contract.
        if "tower_b" in self.active_towers:
            _, hb_s = self.tower_b(batch_data['be_src'], batch_data['bc_src'], batch_data['bs_src'])
            _, hb_d = self.tower_b(batch_data['be_dst'], batch_data['bc_dst'], batch_data['bs_dst'])
            representations["tower_b"] = torch.cat(
                [hb_s, hb_d, hb_d - hb_s, hb_d * hb_s], dim=1,
            )  # [batch_size, 4 * node_expert_width]
        if "tower_c" in self.active_towers:
            _, _, h_c = self.tower_c(batch_data['c_stat'], batch_data['c_dyn'])
            representations["tower_c"] = h_c  # [batch_size, tower_c_width]
        return representations

    def representation_knockout_contract(self) -> dict[str, object]:
        """Describe which tower outputs exist in this structural fit."""
        return {
            "component": self.representation_knockout,
            "active_towers": list(self.active_towers),
            "removed_from_model": self.representation_knockout is not None,
        }

    @property
    def last_representation_knockout_diagnostics(self) -> dict[str, object] | None:
        """Describe the concat width and confirm disabled outputs are absent."""
        record = self._last_representation_knockout_diagnostic_tensors
        if not isinstance(record, Mapping):
            return None
        before = record["before"]
        after = record["after"]
        return {
            **self.representation_knockout_contract(),
            "architecture": "plain_concatenation",
            "head_input_dim": self.head_input_dim,
            "shapes_before": {name: tuple(value.shape) for name, value in before.items()},
            "shapes_after": {name: tuple(value.shape) for name, value in after.items()},
            "inactive_tower_has_representation": self.representation_knockout in after,
        }

    def _fusion_components(self, batch_data, tower_scales=None):
        """Normalize and concatenate active tower representations.

        Args:
            batch_data: Live inputs consumed by active towers.
            tower_scales: Optional numeric scales in active A/B/C order.

        Returns:
            Mapping with the fused tensor [batch_size, sum_active_width] and
            normalized per-tower tensors [batch_size, tower_width].

        Raises:
            ValueError: If the optional scale inventory has the wrong length.
        """
        # 1. Normalize the active outputs without materializing an ablated tower.
        raw = self._tower_representations(batch_data)
        representations = {
            family: getattr(self, f"fusion_norm_{family[-1]}")(value)
            for family, value in raw.items()
        }  # [batch_size, tower_width], float32 on each active module's device
        before = dict(representations)
        if tower_scales is not None:
            if len(tower_scales) != len(self.active_towers):
                raise ValueError("tower_scales must match the active tower inventory.")
            representations = {
                family: representations[family] * float(tower_scales[index])
                for index, family in enumerate(self.active_towers)
            }  # [batch_size, tower_width] per active tower

        # 2. Preserve declared tower order so checkpoint inputs stay deterministic.
        fused = torch.cat(
            [representations[family] for family in self.active_towers], dim=1,
        )  # [batch_size, sum_active_width]
        after = dict(representations)
        self._last_representation_knockout_diagnostic_tensors = {
            "before": {name: value.detach() for name, value in before.items()},
            "after": {name: value.detach() for name, value in after.items()},
        }
        return {
            "boundary_representations": representations,
            "fused": fused,
        }

    def forward_with_representations(self, batch_data, tower_scales=None):
        """Return predictions and the normalized representations used by both heads.

        Args:
            batch_data: Active tower inputs plus probabilistic reference features
                ``prob_feats`` [batch_size, 4], float32 on the model device.
            tower_scales: Optional scales [num_active_towers], applied in active
                A/B/C order before concatenation.

        Returns:
            With the auxiliary head enabled, returns raw prediction
            [batch_size, 1], auxiliary prediction [batch_size, 1], and mapping
            of normalized representations [batch_size, tower_width], all
            float32 on the model device. Without the auxiliary head, returns raw
            prediction and the mapping.
        """
        components = self._fusion_components(batch_data, tower_scales=tower_scales)
        prob_feats = batch_data['prob_feats']  # [batch_size, 4]
        head_input = torch.cat([components["fused"], prob_feats], dim=1)  # [batch_size, head_input_dim]
        raw_shock = self.head(head_input)  # [batch_size, 1]
        representations = components["boundary_representations"]
        if self.use_auxiliary_mse:
            aux_pred = self.auxiliary_head(head_input)  # [batch_size, 1]
            return raw_shock, aux_pred, representations  # [B,1], [B,1], {tower: [B,D]}
        return raw_shock, representations  # [B,1], {tower: [B,D]}

    def forward(self, batch_data):
        """Return the raw prediction and optional auxiliary log-flow prediction.

        Args:
            batch_data: Batch fields consumed by active towers.

        Returns:
            Tuple of raw and auxiliary predictions, each [batch_size, 1], when
            the auxiliary head is enabled; otherwise a raw prediction tensor
            [batch_size, 1].
        """
        result = self.forward_with_representations(batch_data)
        if self.use_auxiliary_mse:
            raw_shock, auxiliary, _ = result
            return raw_shock, auxiliary  # each [batch_size, 1]
        raw_shock, _ = result
        return raw_shock  # [batch_size, 1]
