"""Final rolling and RF-distillation Fusion trainers.

Rolling has no teacher parameter by construction.  Distillation opens/joins
the immutable teacher only in its own function.  Both conditions load the
same serialized initial state and seed-local TowerStateBundle.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from Scientific_Protocol.artifacts import ArtifactError, sha256_file, sha256_json
from Scientific_Protocol.constants import MODEL_INTERFACE_VERSION
from Scientific_Protocol.final_config import FinalSelectedConfiguration
from Scientific_Protocol.final_features import FinalFeatureBundle
from Scientific_Protocol.final_paths import FINAL_CUTOFF_YEAR
from Scientific_Protocol.fusion_initialization import build_initialization_record
from Scientific_Protocol.fusion_initialization import validate_pair_lineage
from Scientific_Protocol.pairing import PairingLineage
from Scientific_Protocol.model_io import (
    extract_final_fusion_state,
    extract_fusion_initial_student_state,
    publish_model_manifest,
    strict_load_fusion_initial_student_state,
    write_model,
)
from Scientific_Protocol.training_logs import publish_training_logs
from Scientific_Protocol.teacher_ledger import validate_teacher_frame
from Comparison.contracts import KNOCKOUT_TOWERS
from Models.fusion_parliament import (
    GravityGatedNet,
    fusion_objective_targets,
    fusion_reference_and_prob_features,
    masked_rf_distillation_loss,
)
from Tuning.adapters.fusion import (
    FUSION_BATCH_SIZE,
    SCHEDULER_GAMMA,
    SCHEDULER_STEP_SIZE,
    append_available_kd_task,
    apply_cagrad,
    calculate_multi_threshold_surge_losses,
)
from .towers import (
    FixedTrainingResult,
    final_randomness_record,
    fixed_budget_loop_fixture_only,
    set_final_seed,
)


FixtureFusionModelFactory = Callable[[Mapping[str, Any], Mapping[str, Any], torch.device], torch.nn.Module]
FixtureFusionLoss = Callable[[torch.nn.Module, Any, str, pd.DataFrame | None], torch.Tensor | float]


def join_teacher_rows(
    rows: pd.DataFrame,
    teacher: pd.DataFrame,
    *,
    missing_key_policy: str = "error",
) -> pd.DataFrame:
    """Keyed teacher join; structural origin-mask absence is explicit, never filled."""
    keys = ["target_year", "source_idx", "destination_idx"]
    required = set(keys) | {"pred_log", "available_mask", "fit_cutoff_year"}
    if not required <= set(teacher.columns):
        raise ArtifactError(f"Teacher ledger lacks keyed-join fields: {sorted(required - set(teacher.columns))}")
    if teacher.duplicated(keys).any():
        raise ArtifactError("Teacher ledger has duplicate keyed rows.")
    if not set(keys) <= set(rows.columns):
        raise ArtifactError("Fusion training rows lack keyed teacher-join columns.")
    if missing_key_policy not in {"error", "unavailable"}:
        raise ArtifactError("Teacher missing-key policy is invalid.")
    joined = rows.merge(
        teacher[keys + ["pred_log", "available_mask", "fit_cutoff_year"]],
        on=keys, how="left", validate="many_to_one", indicator=True,
    )
    missing = joined["_merge"] != "both"
    if missing.any() and missing_key_policy == "error":
        raise ArtifactError("Teacher ledger lacks an intended final Fusion row key.")
    joined["_teacher_key_present"] = ~missing
    if missing.any():
        # A final-2018 row outside this target's causal teacher mask receives
        # supervised Fusion losses but no fabricated RF-distillation target.
        joined.loc[missing, "available_mask"] = False
        joined.loc[missing, "pred_log"] = np.nan
    joined = joined.drop(columns=["_merge"])
    available = joined["available_mask"].astype("boolean").fillna(False).astype(bool)
    if (available & joined["pred_log"].isna()).any():
        raise ArtifactError("Available teacher join row has no prediction.")
    if (available & (joined["fit_cutoff_year"] >= joined["target_year"])).any():
        raise ArtifactError("Teacher join contains a non-causal fit cutoff.")
    return joined


def _load_teacher(provider: Any) -> tuple[pd.DataFrame, str]:
    if callable(provider):
        value = provider()
    else:
        value = provider
    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_file():
            raise ArtifactError(f"RF teacher ledger is missing: {path}")
        frame = pd.read_parquet(path)
        digest = sha256_file(path)
    elif isinstance(value, pd.DataFrame):
        frame = value.copy()
        digest = sha256_json(frame.sort_index(axis=1).to_dict(orient="list"))
    else:
        raise TypeError("Teacher provider must return a DataFrame or parquet path.")
    if frame.empty:
        raise ArtifactError("RF teacher ledger is empty.")
    if int(frame["target_year"].max()) > FINAL_CUTOFF_YEAR:
        raise ArtifactError("RF teacher ledger contains post-2018 rows.")
    return frame, digest


def _fusion_factory_data(features: FinalFeatureBundle) -> dict[str, Any]:
    return {
        "Tower_A": features.tower_a_snapshots,
        "Tower_B": features.tower_b,
        "Tower_C": {
            "c_static": features.tower_c_static,
            "c_dynamic": features.tower_c_dynamic,
        },
    }


def build_fusion_model(
    *,
    selected: FinalSelectedConfiguration,
    features: FinalFeatureBundle,
    tower_bundle: Mapping[str, Any],
    condition: str,
    device: str | torch.device,
    representation_knockout: str | None = None,
) -> GravityGatedNet:
    """Construct the selected active Fusion modules from a Tower bundle.

    Args:
        selected: Typed shared Fusion configuration.
        features: Final feature bundle supplying expert dimensions.
        tower_bundle: Seed-local Tower initialization bundle.
        condition: ``rolling`` or ``rf_distill``.
        device: Model destination device.
        representation_knockout: Optional Tower B or C removed from the model.

    Returns:
        A Fusion model whose state contains only active modules.

    Raises:
        ArtifactError: If selected configuration or tower bundle is invalid.
    """
    if selected.family != "fusion_shared":
        raise ArtifactError("Fusion requires its typed selected configuration.")
    if condition not in {"rolling", "rf_distill"}:
        raise ArtifactError("Unknown final Fusion condition.")
    params = selected.parameters
    try:
        model = GravityGatedNet(
            _fusion_factory_data(features),
            torch.device(device),
            gate_layers=[int(params["gate_width"])],
            head_layers=[int(params["head_1"]), int(params["head_2"])],
            head_dropout=float(params["head_dropout"]),
            init_weight=0.0,
            variant=condition,
            use_auxiliary_mse=True,
            tower_bundle=tower_bundle,
            representation_knockout=representation_knockout,
            beta_max=float(params["beta_max"]),
            allow_detached_tower_a=True,
        ).to(device)
    except Exception as exc:
        raise ArtifactError(f"Canonical GravityGatedNet construction failed: {exc}") from exc
    if model.explicit_tower_bundle_hash != tower_bundle.get("bundle_hash"):
        raise ArtifactError("GravityGatedNet did not retain the exact TowerStateBundle.")
    return model


def materialize_fusion_rows(
    *,
    model: GravityGatedNet,
    features: FinalFeatureBundle,
    device: str | torch.device,
) -> dict[str, np.ndarray]:
    """Prepare target-free row inputs for the model's active Tower set.

    Args:
        model: Full or structurally ablated Fusion model.
        features: Final feature bundle with causal historical features.
        device: Device used for Tower A graph materialization.

    Returns:
        Ordered numpy row arrays containing active expert inputs and targets.

    Raises:
        ArtifactError: If no rows contain complete active Tower history.
    """
    torch_device = torch.device(device)
    model.tower_a.eval()
    tower_a: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for index, snapshot in enumerate(features.tower_a_snapshots):
            tower_a[index] = model.tower_a(
                snapshot.x.to(torch_device),
                snapshot.edge_index.to(torch_device),
                snapshot.edge_attr.to(torch_device),
            ).detach().cpu().numpy()
    b_sequence = int(model.tower_sequence_lengths.get("tower_b", 0))
    c_sequence = int(model.tower_sequence_lengths.get("tower_c", 0))
    base = {key: np.asarray(value) for key, value in features.fusion_rows.items()}
    keep = base["target_index"] >= max(5, b_sequence, c_sequence)
    if not np.any(keep):
        raise ArtifactError("Fusion has no rows with complete selected tower histories.")
    data = {key: value[keep] for key, value in base.items()}
    block_names = [
        "z_a_src", "z_a_dst", "tower_a_snapshot_index",
        "tower_a_source_index", "tower_a_destination_index",
    ]
    if "tower_b" in model.active_towers:
        block_names.extend((
            "be_src", "bc_src", "bs_src", "be_dst", "bc_dst", "bs_dst",
        ))
    if "tower_c" in model.active_towers:
        block_names.extend(("c_stat", "c_dyn"))
    blocks: dict[str, list[np.ndarray]] = {key: [] for key in block_names}
    for target_index in np.unique(data["target_index"]).astype(int):
        selected_rows = np.flatnonzero(data["target_index"] == target_index)
        sources = data["source_idx"][selected_rows].astype(int)
        destinations = data["destination_idx"][selected_rows].astype(int)
        embedding = tower_a[target_index - 1]
        blocks["z_a_src"].append(embedding[sources])
        blocks["z_a_dst"].append(embedding[destinations])
        if "tower_b" in model.active_towers:
            for short, feature_key in (
                ("be", "x_econ"), ("bc", "x_conf"), ("bs", "x_soc")
            ):
                branch = np.asarray(features.tower_b[feature_key])
                blocks[f"{short}_src"].append(
                    branch[sources, target_index - b_sequence:target_index]
                )
                blocks[f"{short}_dst"].append(
                    branch[destinations, target_index - b_sequence:target_index]
                )
        if "tower_c" in model.active_towers:
            blocks["c_stat"].append(features.tower_c_static[sources, destinations])
            blocks["c_dyn"].append(
                features.tower_c_dynamic[
                    sources, destinations,
                    target_index - c_sequence:target_index, :
                ]
            )
        blocks["tower_a_snapshot_index"].append(
            np.full(len(selected_rows), target_index - 1, dtype=np.int64)
        )
        blocks["tower_a_source_index"].append(sources)
        blocks["tower_a_destination_index"].append(destinations)
    # Blocks were grouped by ascending target index, identical to builder order.
    data.update({key: np.concatenate(value) for key, value in blocks.items()})
    return data


def batch_partition_sizes(
    sample_count: int, batch_size: int = FUSION_BATCH_SIZE,
) -> tuple[int, ...]:
    """Authoritative Fusion partition with deterministic terminal-singleton merge."""
    if int(sample_count) < 1 or int(batch_size) < 1:
        raise ArtifactError("Fusion batch partition requires positive samples/batch size.")
    sizes = [
        min(int(batch_size), int(sample_count) - start)
        for start in range(0, int(sample_count), int(batch_size))
    ]
    # BatchNorm-like training paths must not receive an isolated final row.
    # Merge only that row backward; all other batches use configured size.
    if len(sizes) > 1 and sizes[-1] == 1:
        sizes[-2] = sizes[-2] + sizes[-1]
        sizes.pop()
    if not sizes or any(size < 1 for size in sizes) or sum(sizes) != sample_count:
        raise ArtifactError("Fusion batch partition is invalid.")
    return tuple(sizes)


def build_replay_plans(
    *,
    sample_count: int,
    burn_in_epochs: int,
    rolling_post_epochs: int,
    rf_distill_post_epochs: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if sample_count < 2:
        raise ArtifactError("Fusion replay plan requires at least two samples.")
    maximum = burn_in_epochs + max(rolling_post_epochs, rf_distill_post_epochs)
    rng = np.random.default_rng(int(seed))
    permutations = [
        rng.permutation(sample_count).astype(int).tolist() for _ in range(maximum)
    ]
    partition = batch_partition_sizes(sample_count)
    randomness = {
        "schema_version": "scientific_final_randomness_plan_v1",
        "total_epoch_capacity": maximum,
        "batch_seeds": [
            rng.integers(0, 2**31 - 1, size=len(partition)).astype(int).tolist()
            for _ in range(maximum)
        ],
    }
    sampler = {
        "schema_version": "scientific_final_sampler_plan_v1",
        "sample_count": int(sample_count),
        "batch_size": FUSION_BATCH_SIZE,
        "batch_count": len(partition),
        "batch_sizes": list(partition),
        "batch_partition_hash": sha256_json(list(partition)),
        "singleton_merge_policy": "merge_terminal_singleton_backward",
        "total_epoch_capacity": maximum,
        "burn_in_epochs": int(burn_in_epochs),
        "condition_post_epochs": {
            "rolling": int(rolling_post_epochs),
            "rf_distill": int(rf_distill_post_epochs),
        },
        "epoch_permutations": permutations,
    }
    return sampler, randomness


def build_final_fusion_initialization(
    *,
    seed: int,
    selected: FinalSelectedConfiguration,
    features: FinalFeatureBundle,
    tower_bundle: Mapping[str, Any],
    device: str | torch.device,
    rolling_post_epochs: int | None = None,
    rf_distill_post_epochs: int | None = None,
    test_burn_in_epochs: int | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    torch_device = torch.device(device)
    set_final_seed(seed, device=torch_device)
    model = build_fusion_model(
        selected=selected, features=features, tower_bundle=tower_bundle,
        condition="rolling", device=torch_device,
    )
    rows = materialize_fusion_rows(model=model, features=features, device=torch_device)
    rolling_budget = (
        selected.budget_for("rolling")
        if rolling_post_epochs is None else int(rolling_post_epochs)
    )
    distill_budget = (
        selected.budget_for("rf_distill")
        if rf_distill_post_epochs is None else int(rf_distill_post_epochs)
    )
    sampler, randomness = build_replay_plans(
        sample_count=len(rows["true_log"]),
        burn_in_epochs=(
            int(selected.parameters["burn_in_epochs"])
            if test_burn_in_epochs is None else int(test_burn_in_epochs)
        ),
        rolling_post_epochs=rolling_budget,
        rf_distill_post_epochs=distill_budget,
        seed=seed,
    )
    record = build_initialization_record(
        seed=seed, state=extract_fusion_initial_student_state(model),
        tower_bundle_hash=str(tower_bundle["bundle_hash"]),
        sampler_plan=sampler, randomness_plan=randomness,
        lineage_namespace="scientific_final_fusion_v1",
    )
    return record, rows


def architecture_matched_fusion_initialization(
    *,
    model: GravityGatedNet,
    initialization: Mapping[str, Any],
    tower_bundle: Mapping[str, Any],
    seed: int,
    representation_knockout: str | None,
) -> dict[str, Any]:
    """Derive a deterministic student lineage for the model's active topology.

    The caller must seed the model construction with ``seed`` before passing it
    here. Full models retain the shared parent student state; knockouts record
    their shape-matched heads while reusing the parent's sample and RNG plans.

    Args:
        model: Seeded full or structurally ablated Fusion model.
        initialization: Parent initialization, including sampler and RNG plans.
        tower_bundle: Seed-local Tower state bundle shared with the parent.
        seed: Final fit seed used to instantiate ``model``.
        representation_knockout: Removed Tower B or C, or None for full Fusion.

    Returns:
        Initialization mapping with state tensors, [parameter shape], and the
        lineage hashes required to validate this model's checkpoint.

    Raises:
        ArtifactError: If the parent initialization or knockout identity differs.
    """
    if int(initialization.get("seed", -1)) != int(seed):
        raise ArtifactError("Fusion initialization seed mismatch.")
    if initialization.get("tower_bundle_hash") != tower_bundle.get("bundle_hash"):
        raise ArtifactError("Fusion initialization/TowerStateBundle mismatch.")
    if model.representation_knockout != representation_knockout:
        raise ArtifactError("Fusion model and initialization knockout differ.")
    effective = dict(initialization)
    if representation_knockout is None:
        return effective
    if representation_knockout not in KNOCKOUT_TOWERS:
        raise ArtifactError("Unknown Fusion representation knockout.")
    state = extract_fusion_initial_student_state(model)
    lineage = PairingLineage.create(
        state=state,
        tower_bundle_hash=str(tower_bundle["bundle_hash"]),
        sampler_plan=initialization["sampler_plan"],
        seed=int(seed),
        lineage_namespace=f"ablation:{representation_knockout}",
    )
    effective.update({
        "state": state,
        "initial_student_state_hash": lineage.initial_student_state_hash,
        "pairing_lineage_id": lineage.pairing_lineage_id,
    })
    return effective


def _batch_indices(order: np.ndarray) -> list[np.ndarray]:
    sizes = batch_partition_sizes(len(order))
    offsets = np.cumsum((0, *sizes))
    return [order[offsets[i]:offsets[i + 1]] for i in range(len(sizes))]


def _tensor_batch(
    data: Mapping[str, np.ndarray],
    selected: np.ndarray,
    *,
    device: torch.device,
    tower_a_snapshots: Sequence[Any],
    probabilistic_features: np.ndarray,
    condition_reference_log: np.ndarray,
    active_towers: Sequence[str] = ("tower_a", "tower_b", "tower_c"),
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Tensorize selected rows for exactly the present Tower modules.

    Args:
        data: Materialized final Fusion rows.
        selected: Selected row indexes, [batch_size].
        device: Destination torch device.
        tower_a_snapshots: Graph snapshots required by the active Tower A.
        probabilistic_features: Four reference features, [rows, 4].
        condition_reference_log: Residual anchor values, [rows].
        active_towers: Ordered active family names, A/B/C.

    Returns:
        Feature and target tensor mappings on ``device``.
    """
    feature_keys = ["z_a_src", "z_a_dst"]
    if "tower_b" in active_towers:
        feature_keys.extend((
            "be_src", "bc_src", "bs_src", "be_dst", "bc_dst", "bs_dst",
        ))
    if "tower_c" in active_towers:
        feature_keys.extend(("c_stat", "c_dyn"))
    batch = {
        key: torch.as_tensor(
            data[key][selected], dtype=torch.float32, device=device,
        )
        for key in feature_keys
    }
    batch["prob_feats"] = torch.as_tensor(
        probabilistic_features[selected], dtype=torch.float32, device=device,
    )
    batch["tower_a_snapshot_index"] = torch.as_tensor(
        data["tower_a_snapshot_index"][selected], dtype=torch.long, device=device,
    )
    batch["tower_a_source_index"] = torch.as_tensor(
        data["tower_a_source_index"][selected], dtype=torch.long, device=device,
    )
    batch["tower_a_destination_index"] = torch.as_tensor(
        data["tower_a_destination_index"][selected], dtype=torch.long, device=device,
    )
    batch["tower_a_snapshots"] = tuple(
        {
            "x": snapshot.x.to(device),
            "edge_index": snapshot.edge_index.to(device),
            "edge_attr": snapshot.edge_attr.to(device),
        }
        for snapshot in tower_a_snapshots
    )
    targets = {
        key: torch.as_tensor(
            data[key][selected], dtype=torch.float32, device=device,
        ).reshape(-1)
        for key in ("reference_log", "previous_log", "true_log")
    }
    targets["condition_reference_log"] = torch.as_tensor(
        condition_reference_log[selected], dtype=torch.float32, device=device,
    ).reshape(-1)
    return batch, targets


def condition_reference_and_prob_features(
    *,
    condition: str,
    rows: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized canonical residual-anchor/head-feature contract."""
    if condition not in {"rolling", "rf_distill"}:
        raise ArtifactError("Unknown final Fusion condition.")
    rolling = np.asarray(rows["reference_log"], dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(rolling)):
        raise ArtifactError("Rolling Fusion reference contains non-finite values.")
    reference, features = fusion_reference_and_prob_features(
        condition,
        rolling_reference_log=torch.as_tensor(rolling),
    )
    return (
        reference.detach().cpu().numpy().astype(np.float32, copy=False),
        features.detach().cpu().numpy().astype(np.float32, copy=False),
    )


def train_final_fusion_condition(
    *,
    condition: str,
    seed: int,
    selected: FinalSelectedConfiguration,
    initialization: Mapping[str, Any],
    tower_bundle: Mapping[str, Any],
    features: FinalFeatureBundle,
    rows: Mapping[str, np.ndarray],
    epoch_budget: int,
    checkpoint_path: Path | str,
    manifest_path: Path | str,
    provenance: Mapping[str, Any],
    device: str | torch.device,
    teacher_frame: pd.DataFrame | None = None,
    teacher_hash: str | None = None,
    selected_rf_config_hash: str | None = None,
    test_burn_in_epochs: int | None = None,
    representation_knockout: str | None = None,
    training_log_condition: str | None = None,
) -> FixedTrainingResult:
    """Train a paired Fusion condition with only its active Tower modules.

    Args:
        condition: ``rolling`` or ``rf_distill`` parent condition.
        seed: Final model seed.
        selected: Typed selected Fusion configuration.
        initialization: Parent sample and randomness plan.
        tower_bundle: Seed-local source states for active Towers.
        features: Final preprocessed feature bundle.
        rows: Materialized final training rows.
        epoch_budget: Selected post-burn-in budget for this condition.
        checkpoint_path: Destination for the model checkpoint.
        manifest_path: Destination for completion metadata.
        provenance: Data and fit provenance fields.
        device: Training device.
        teacher_frame: Causal RF teacher rows required by distillation.
        teacher_hash: Immutable teacher ledger identity.
        selected_rf_config_hash: RF teacher configuration identity.
        test_burn_in_epochs: Fixture-only burn-in override.
        representation_knockout: Optional Tower B or C removed from the fit.
        training_log_condition: Optional registry condition override.

    Returns:
        Fixed-training result, checkpoint state, and final manifest.

    Raises:
        ArtifactError: If lineage, replay inputs, training, or state is invalid.
    """
    if condition not in {"rolling", "rf_distill"}:
        raise ArtifactError("Unknown final Fusion condition.")
    if representation_knockout is not None and representation_knockout not in KNOCKOUT_TOWERS:
        raise ArtifactError("Unknown Fusion representation knockout.")
    if condition == "rolling" and any(
        value is not None for value in (teacher_frame, teacher_hash)
    ):
        raise ArtifactError("Rolling Fusion cannot receive teacher artifacts.")
    if condition == "rf_distill":
        if teacher_frame is None or not teacher_hash or not selected_rf_config_hash:
            raise ArtifactError("RF-distillation requires its immutable teacher ledger.")
        validate_teacher_frame(
            teacher_frame, selected_rf_config_hash=selected_rf_config_hash,
        )
    torch_device = torch.device(device)
    set_final_seed(seed, device=torch_device)
    model = build_fusion_model(
        selected=selected, features=features, tower_bundle=tower_bundle,
        condition=condition, device=torch_device,
        representation_knockout=representation_knockout,
    )
    effective_initialization = architecture_matched_fusion_initialization(
        model=model, initialization=initialization, tower_bundle=tower_bundle,
        seed=seed, representation_knockout=representation_knockout,
    )
    try:
        strict_load_fusion_initial_student_state(model, effective_initialization["state"])
    except Exception as exc:
        raise ArtifactError(f"Fusion initial student state is incompatible: {exc}") from exc
    sampler = initialization.get("sampler_plan")
    randomness = initialization.get("randomness_plan")
    if not isinstance(sampler, Mapping) or not isinstance(randomness, Mapping):
        raise ArtifactError("Fusion initialization replay plans are missing.")
    expected_count = len(rows["true_log"])
    if int(sampler.get("sample_count", -1)) != expected_count:
        raise ArtifactError("Fusion sampler inventory differs from final feature rows.")
    if test_burn_in_epochs is not None and provenance.get("test_fixture") is not True:
        raise ArtifactError("Reduced Fusion burn-in is restricted to fixture smoke.")
    burn_in = (
        int(selected.parameters["burn_in_epochs"])
        if test_burn_in_epochs is None else int(test_burn_in_epochs)
    )
    if int(sampler.get("burn_in_epochs", -1)) != burn_in:
        raise ArtifactError("Fusion burn-in is incompatible with replay plan.")
    expected_budget = int(sampler["condition_post_epochs"][condition])
    if int(epoch_budget) != expected_budget:
        raise ArtifactError("Fusion condition budget is incompatible with replay plan.")
    total_epochs = burn_in + int(epoch_budget)
    if (
        len(sampler.get("epoch_permutations", ())) < total_epochs
        or len(randomness.get("batch_seeds", ())) < total_epochs
    ):
        raise ArtifactError("Fusion replay plan is shorter than requested training.")

    condition_reference, probabilistic = condition_reference_and_prob_features(
        condition=condition, rows=rows,
    )

    # 1. Register only active Towers; the residual and prediction heads share
    # the structural model dimensions selected above.
    decoder_parameters = [*model.head.parameters(), *model.auxiliary_head.parameters()]
    if hasattr(model, "gate"):
        decoder_parameters.extend(model.gate.parameters())
    tower_parameters = {
        family: list(getattr(model, family).parameters())
        for family in model.active_towers
    }
    fusion_parameters = [
        *decoder_parameters,
        *(
            parameter
            for family in model.active_towers
            for parameter in getattr(model, f"fusion_norm_{family[-1]}").parameters()
        ),
        *model.tower_a_projection.parameters(),
        model.beta_logit,
    ]
    optimizer_groups = [
        {
            "name": family,
            "params": parameters,
            "lr": float(selected.parameters[f"{family}_lr"]),
        }
        for family, parameters in tower_parameters.items()
    ]
    optimizer_groups.append({
        "name": "fusion", "params": fusion_parameters,
        "lr": float(selected.parameters["fusion_lr"]),
    })
    optimizer = torch.optim.Adam(
        optimizer_groups, weight_decay=float(selected.parameters["weight_decay"]),
    )
    scheduler = None
    post_enabled = False
    history: list[Mapping[str, Any]] = []
    task_counts: list[int] = []
    knockout_diagnostics: Mapping[str, Any] | None = None
    # 2. Replay the parent sample schedule while fitting active modules only.
    for total_epoch in range(1, total_epochs + 1):
        in_burn_in = total_epoch <= burn_in
        for parameter in decoder_parameters:
            parameter.requires_grad = not in_burn_in
        for parameter in (
            *(parameter for values in tower_parameters.values() for parameter in values),
            *(parameter for family in model.active_towers for parameter in getattr(model, f"fusion_norm_{family[-1]}").parameters()),
            *model.tower_a_projection.parameters(), model.beta_logit,
        ):
            parameter.requires_grad = True
        if not in_burn_in and not post_enabled:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=SCHEDULER_STEP_SIZE, gamma=SCHEDULER_GAMMA,
            )
            post_enabled = True
        order = np.asarray(
            sampler["epoch_permutations"][total_epoch - 1], dtype=np.int64,
        )
        if len(order) != expected_count or set(order.tolist()) != set(range(expected_count)):
            raise ArtifactError("Fusion replay permutation is invalid.")
        model.train()
        if in_burn_in:
            if hasattr(model, "gate"):
                model.gate.eval()
            model.head.eval()
            model.auxiliary_head.eval()
        epoch_losses = []
        batches = _batch_indices(order)
        runtime_sizes = [len(batch) for batch in batches]
        if (
            runtime_sizes != sampler.get("batch_sizes")
            or len(batches) != sampler.get("batch_count")
            or sha256_json(runtime_sizes) != sampler.get("batch_partition_hash")
            or sampler.get("singleton_merge_policy")
            != "merge_terminal_singleton_backward"
        ):
            raise ArtifactError("Fusion runtime batch partition differs from replay plan.")
        epoch_seeds = randomness["batch_seeds"][total_epoch - 1]
        if len(epoch_seeds) != len(batches):
            raise ArtifactError("Fusion randomness plan batch inventory mismatch.")
        for batch_number, selected_rows in enumerate(batches):
            torch.manual_seed(int(epoch_seeds[batch_number]))
            optimizer.zero_grad(set_to_none=False)
            batch, targets = _tensor_batch(
                rows, selected_rows, device=torch_device,
                tower_a_snapshots=features.tower_a_snapshots,
                probabilistic_features=probabilistic,
                condition_reference_log=condition_reference,
                active_towers=model.active_towers,
            )
            prediction, weights, auxiliary = model(batch)
            if representation_knockout is not None:
                current_diagnostics = model.representation_knockout_contract()
                if (
                    not isinstance(current_diagnostics, Mapping)
                    or current_diagnostics.get("component")
                    != representation_knockout
                    or current_diagnostics.get("removed_from_model") is not True
                    or representation_knockout in current_diagnostics.get("active_towers", ())
                    or hasattr(model, representation_knockout)
                ):
                    raise ArtifactError(
                        "Fusion representation knockout remains in the fitted model."
                    )
            prediction = prediction.reshape(-1)
            target_residual = (
                targets["true_log"] - targets["condition_reference_log"]
            )
            with torch.no_grad():
                delta = torch.median(
                    torch.abs(prediction - target_residual)
                ).clamp(min=1e-4)
            main_loss = F.huber_loss(
                prediction, target_residual, delta=float(delta.item()),
            )
            auxiliary_target, pred_delta, true_delta = fusion_objective_targets(
                prediction, target_residual, targets["true_log"],
                targets["condition_reference_log"], targets["previous_log"],
                variant=condition,
            )
            tasks = [
                main_loss,
                *calculate_multi_threshold_surge_losses(pred_delta, true_delta),
                float(selected.parameters["auxiliary_absolute_log_coefficient"])
                * F.mse_loss(auxiliary.reshape(-1), auxiliary_target),
            ]
            if condition == "rf_distill":
                batch_keys = pd.DataFrame({
                    "target_year": np.asarray(rows["target_year"])[selected_rows],
                    "source_idx": np.asarray(rows["source_idx"])[selected_rows],
                    "destination_idx": np.asarray(rows["destination_idx"])[selected_rows],
                })
                joined = join_teacher_rows(
                    batch_keys, teacher_frame, missing_key_policy="unavailable"
                )
                available = joined["available_mask"].fillna(False).to_numpy(dtype=bool)
                teacher_residual = np.full(len(joined), np.nan, dtype=np.float32)
                teacher_residual[available] = (
                    joined.loc[available, "pred_log"].to_numpy(dtype=np.float32)
                    - np.asarray(rows["reference_log"])[selected_rows][available]
                )
                kd_loss = masked_rf_distillation_loss(
                    prediction,
                    torch.as_tensor(teacher_residual, device=torch_device),
                    torch.as_tensor(available, dtype=torch.bool, device=torch_device),
                    kd_lambda=float(selected.parameters["kd_coefficient"]),
                )
                tasks = append_available_kd_task(tasks, kd_loss)
            if not all(torch.isfinite(task).all() for task in tasks):
                raise ArtifactError("Fusion training produced a non-finite loss.")
            entropy_gradients = {}
            if hasattr(model, "gate"):
                entropy = model.get_attention_entropy(weights)
                if not torch.isfinite(entropy):
                    raise ArtifactError("Fusion attention entropy is non-finite.")
                (-float(selected.parameters["entropy_coefficient"]) * entropy).backward(
                    retain_graph=True
                )
                entropy_gradients = {
                    name: None if parameter.grad is None else parameter.grad.detach().clone()
                    for name, parameter in model.named_parameters()
                }
            optimizer.zero_grad(set_to_none=False)
            apply_cagrad(
                model, tasks, alpha=float(selected.parameters["cagrad_alpha"]),
            )
            for name, parameter in model.named_parameters():
                gradient = entropy_gradients.get(name)
                if gradient is not None and parameter.requires_grad:
                    if parameter.grad is None:
                        parameter.grad = gradient
                    else:
                        parameter.grad.add_(gradient)
            optimizer.step()
            task_counts.append(len(tasks))
            epoch_losses.append(float(main_loss.detach().cpu()))
        if scheduler is not None:
            scheduler.step()
        history.append({
            "epoch": total_epoch,
            "phase": "burn_in" if in_burn_in else "post_burn_in",
            "main_huber_loss": float(np.mean(epoch_losses)),
            "task_counts": sorted(set(task_counts[-len(batches):])),
            "optimizer_group_lrs": {
                str(group["name"]): float(group["lr"])
                for group in optimizer.param_groups
            },
            "batch_count": len(batches),
            "finite_assertions_passed": True,
        })
    # 3. Publish architecture-specific state and diagnostics for strict reload.
    if representation_knockout is not None:
        current_diagnostics = model.last_representation_knockout_diagnostics
        if not isinstance(current_diagnostics, Mapping):
            raise ArtifactError("Fusion representation knockout diagnostics are unavailable.")
        knockout_diagnostics = dict(current_diagnostics)
    checkpoint = Path(checkpoint_path)
    checkpoint_payload = extract_final_fusion_state(
        model, condition=condition, seed=seed, tower_bundle=tower_bundle,
        initial_student_state_hash=effective_initialization["initial_student_state_hash"],
        shared_config_hash=selected.selected_parameters_hash,
    )
    checkpoint_hash = write_model(checkpoint, checkpoint_payload)
    log_refs = publish_training_logs(
        manifest_path=manifest_path, family="fusion",
        condition=(
            condition
            if training_log_condition is None
            else str(training_log_condition)
        ),
        seed=seed, history=history,
        exact_budget={
            "burn_in_epochs": burn_in,
            "post_burn_in_epochs": int(epoch_budget),
            "total_epochs": total_epochs,
        },
        actual_epoch_count=total_epochs,
        scope_eligible_row_count=int(
            provenance.get("scope_eligible_row_count", 0)
        ),
        training_sample_count=len(rows["true_log"]),
        selected_parameter_hash=selected.selected_parameters_hash,
        checkpoint_sha256=checkpoint_hash,
    )
    payload = {
        "schema_version": "scientific_final_model_manifest_v1",
        "artifact_version": "scientific_final_v1",
        "family": "fusion",
        "condition": condition,
        "seed": int(seed),
        "model_interface_version": MODEL_INTERFACE_VERSION,
        "shared_config_hash": selected.selected_parameters_hash,
        "fusion_checkpoint_schema": "scientific_final_fusion_checkpoint_v1",
        "selected_config_hash": selected.selected_parameters_hash,
        "selected_record_hash": selected.selected_record_hash,
        "selected_artifact_path": selected.selected_artifact_path,
        "selected_artifact_hash": selected.selected_artifact_hash,
        "final_budget_derivation_hash": selected.final_budget_derivation_hash,
        "burn_in_epochs": burn_in,
        "post_burn_in_epochs": int(epoch_budget),
        "total_epoch_count": total_epochs,
        "exact_epoch_count": total_epochs,
        "training_year_range": (
            [int(features.years[0]), int(features.years[-1])]
            if provenance.get("test_fixture") is True
            else [1995, FINAL_CUTOFF_YEAR]
        ),
        "validation_used": False,
        "test_accessed": False,
        "no_validation_assertion": True,
        "no_test_assertion": True,
        "tower_bundle_hash": initialization["tower_bundle_hash"],
        "initial_student_state_hash": effective_initialization["initial_student_state_hash"],
        "sampler_plan_hash": initialization["sampler_plan_hash"],
        "randomness_plan_hash": initialization["randomness_plan_hash"],
        "pairing_lineage_id": effective_initialization["pairing_lineage_id"],
        "parent_pairing_lineage_id": initialization["pairing_lineage_id"],
        "pairing_validation_status": "validated",
        "teacher_ledger_hash": teacher_hash if condition == "rf_distill" else None,
        "comparison_included": True,
        "condition_reference_semantics": "rolling_five_year_reference_log",
        "residual_target_formula": "true_log - rolling_reference_log",
        "reconstruction_formula": "rolling_reference_log + predicted_residual",
        "device": str(torch_device),
        "scope_eligible_row_count": int(
            provenance.get("scope_eligible_row_count", 0)
        ),
        "training_sample_count": len(rows["true_log"]),
        "source_hashes": dict(provenance.get("source_hashes", {})),
        "data_hashes": dict(provenance.get("data_hashes", {})),
        "node_order_hash": provenance.get("node_order_hash"),
        "preprocessor_hash": provenance.get("preprocessor_hash"),
        "mask_hash": provenance.get("mask_hash"),
        "randomness": final_randomness_record(seed, torch_device),
        "training_diagnostics": {
            "canonical_model_class": "Models.fusion_parliament.GravityGatedNet",
            "cagrad_invoked": True,
            "cagrad_task_counts": sorted(set(task_counts)),
            "batch_size": FUSION_BATCH_SIZE,
            "scheduler_step_size": SCHEDULER_STEP_SIZE,
            "scheduler_gamma": SCHEDULER_GAMMA,
            "sampler_replayed": True,
            "randomness_replayed": True,
            "burn_in_shared_frozen": True,
            "optimizer_groups": [*model.active_towers, "fusion"],
            "representation_knockout_component": representation_knockout,
            "representation_knockout_diagnostics": knockout_diagnostics,
        },
        "representation_knockout_component": representation_knockout,
        "representation_knockout_semantics": (
            None
            if representation_knockout is None
            else "tower_absent_from_model"
        ),
        "active_towers": list(model.active_towers),
        **log_refs,
        "checkpoint_sha256": checkpoint_hash,
        "test_fixture": provenance.get("test_fixture") is True,
        "production_eligible": provenance.get("test_fixture") is not True,
        "evaluation_eligible": provenance.get("test_fixture") is not True,
        "outer_test_2019_2023_accessed": False,
    }
    published = (
        publish_model_manifest(
            model_path=checkpoint, manifest_path=manifest_path, manifest=payload,
        )
        if representation_knockout is None
        else payload
    )
    return FixedTrainingResult(
        "fusion", seed, total_epochs, checkpoint_payload, tuple(history),
        checkpoint_hash, published,
    )


def _train_condition_fixture_only(
    *, condition: str, seed: int, selected_config: Mapping[str, Any], condition_config: Mapping[str, Any],
    initialization: Mapping[str, Any], tower_bundle: Mapping[str, Any], model_factory: FixtureFusionModelFactory,
    batches: Iterable[Any] | Callable[[int], Iterable[Any]], loss_fn: FixtureFusionLoss,
    checkpoint_path: Path | str, manifest_path: Path | str, provenance: Mapping[str, Any],
    device: str | torch.device, teacher: pd.DataFrame | None = None, teacher_hash: str | None = None,
) -> FixedTrainingResult:
    """Test-only arbitrary-injection path; unreachable from production CLI."""
    if condition not in {"rolling", "rf_distill"}:
        raise ArtifactError("Unknown final Fusion condition.")
    torch_device = torch.device(device)
    set_final_seed(int(seed), device=torch_device)
    if torch_device.type == "cuda" and str(torch_device) != "cuda:0":
        raise ArtifactError("Final Fusion must address logical cuda:0.")
    model = model_factory(dict(selected_config), tower_bundle, torch_device).to(torch_device)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Fusion model factory must return torch.nn.Module.")
    initial_state = initialization.get("state")
    if not isinstance(initial_state, Mapping):
        raise ArtifactError("Fusion initialization has no serialized student state.")
    try:
        model.load_state_dict(initial_state, strict=True)
    except Exception as exc:
        raise ArtifactError(f"Fusion initial student state does not match model: {exc}") from exc
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(selected_config.get("fusion_lr", selected_config.get("lr", 1e-3))),
        weight_decay=float(selected_config.get("weight_decay", 0.0)),
    )
    burn_in = int(selected_config.get("burn_in_epochs", 0))
    post_value = condition_config.get("post_burn_in_epochs", condition_config.get("final_epoch_budget", 0))
    if isinstance(post_value, Mapping):
        post_value = post_value.get(condition, 0)
    post_budget = int(post_value)
    if burn_in < 0 or post_budget < 1:
        raise ArtifactError("Fusion burn-in/post-burn-in budgets are invalid.")
    total_epochs = burn_in + post_budget
    history, diagnostics = fixed_budget_loop_fixture_only(
        model,
        epochs=total_epochs,
        batches=batches,
        loss_fn=lambda current, batch: loss_fn(current, batch, condition, teacher),
        optimizer=optimizer, device=torch_device,
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5),
    )
    checkpoint = Path(checkpoint_path)
    manifest = Path(manifest_path)
    checkpoint_hash = write_model(checkpoint, model)
    shared = dict(selected_config)
    shared.pop("kd_coefficient", None)
    selected_hash = sha256_json(dict(selected_config))
    fixture_count = int(provenance.get("training_row_count", 0))
    log_refs = publish_training_logs(
        manifest_path=manifest, family="fusion_fixture", condition=condition,
        seed=int(seed), history=history,
        exact_budget={
            "burn_in_epochs": burn_in,
            "post_burn_in_epochs": post_budget,
            "total_epochs": total_epochs,
        },
        actual_epoch_count=total_epochs,
        scope_eligible_row_count=fixture_count,
        training_sample_count=fixture_count,
        selected_parameter_hash=selected_hash,
        checkpoint_sha256=checkpoint_hash,
    )
    payload = {
        "schema_version": "scientific_final_model_manifest_v1",
        "artifact_version": "scientific_final_v1",
        "family": "fusion_fixture",
        "condition": condition,
        "seed": int(seed),
        "model_interface_version": MODEL_INTERFACE_VERSION,
        "shared_config_hash": sha256_json(shared),
        "selected_config_hash": selected_hash,
        "condition_config": dict(condition_config),
        "burn_in_epochs": burn_in,
        "post_burn_in_epochs": post_budget,
        "total_epoch_count": total_epochs,
        "exact_epoch_count": total_epochs,
        "training_year_range": [1995, FINAL_CUTOFF_YEAR],
        "validation_used": False,
        "test_accessed": False,
        "no_validation_assertion": True,
        "no_test_assertion": True,
        "tower_bundle_hash": initialization.get("tower_bundle_hash"),
        "initial_student_state_hash": initialization.get("initial_student_state_hash"),
        "sampler_plan_hash": initialization.get("sampler_plan_hash"),
        "randomness_plan_hash": initialization.get("randomness_plan_hash"),
        "pairing_lineage_id": initialization.get("pairing_lineage_id"),
        "pairing_validation_status": "validated",
        "teacher_ledger_hash": teacher_hash if condition == "rf_distill" else None,
        "comparison_included": True,
        "device": str(torch_device),
        "scope_eligible_row_count": fixture_count,
        "training_sample_count": fixture_count,
        "source_hashes": dict(provenance.get("source_hashes", {})),
        "data_hashes": dict(provenance.get("data_hashes", {})),
        "node_order_hash": provenance.get("node_order_hash"),
        "preprocessor_hash": provenance.get("preprocessor_hash"),
        "mask_hash": provenance.get("mask_hash"),
        "training_diagnostics": {
            **diagnostics,
            "cagrad_task_count": 7 + int(
                condition == "rf_distill" and teacher is not None
                and bool(
                    teacher.get(
                        "available_mask", pd.Series(dtype=bool)
                    ).astype(bool).any()
                )
            ),
        },
        "test_fixture": True,
        "production_eligible": False,
        **log_refs,
        "checkpoint_sha256": checkpoint_hash,
    }
    published = publish_model_manifest(model_path=checkpoint, manifest_path=manifest, manifest=payload)
    return FixedTrainingResult("fusion", int(seed), total_epochs, model.state_dict(), history, checkpoint_hash, published)


def train_rolling_fixture_only(
    *, seed: int, selected_config: Mapping[str, Any], initialization: Mapping[str, Any], tower_bundle: Mapping[str, Any],
    model_factory: FixtureFusionModelFactory, batches: Iterable[Any] | Callable[[int], Iterable[Any]], loss_fn: FixtureFusionLoss,
    checkpoint_path: Path | str, manifest_path: Path | str, provenance: Mapping[str, Any], device: str | torch.device = "cpu",
) -> FixedTrainingResult:
    """Train rolling Fusion.  Signature has no teacher dependency."""
    post_budget = selected_config.get("rolling_post_burn_in_epochs", selected_config.get("rolling_final_epoch_budget"))
    if post_budget is None and isinstance(selected_config.get("final_epoch_budget"), Mapping):
        post_budget = selected_config["final_epoch_budget"].get("rolling")
    return _train_condition_fixture_only(
        condition="rolling", seed=seed, selected_config=selected_config,
        condition_config={"post_burn_in_epochs": post_budget},
        initialization=initialization, tower_bundle=tower_bundle, model_factory=model_factory,
        batches=batches, loss_fn=loss_fn, checkpoint_path=checkpoint_path, manifest_path=manifest_path,
        provenance=provenance, device=device,
    )


def train_rf_distill_fixture_only(
    *, seed: int, selected_config: Mapping[str, Any], initialization: Mapping[str, Any], tower_bundle: Mapping[str, Any],
    model_factory: FixtureFusionModelFactory, batches: Iterable[Any] | Callable[[int], Iterable[Any]], loss_fn: FixtureFusionLoss,
    teacher_provider: Any, checkpoint_path: Path | str, manifest_path: Path | str, provenance: Mapping[str, Any],
    device: str | torch.device = "cpu",
) -> FixedTrainingResult:
    """Train RF-distillation Fusion and open teacher only here."""
    teacher, teacher_hash = _load_teacher(teacher_provider)
    post_budget = selected_config.get("rf_distill_post_burn_in_epochs", selected_config.get("rf_distill_final_epoch_budget"))
    if post_budget is None and isinstance(selected_config.get("final_epoch_budget"), Mapping):
        post_budget = selected_config["final_epoch_budget"].get("rf_distill")
    return _train_condition_fixture_only(
        condition="rf_distill", seed=seed, selected_config=selected_config,
        condition_config={"post_burn_in_epochs": post_budget, "kd_coefficient": selected_config.get("kd_coefficient")},
        initialization=initialization, tower_bundle=tower_bundle, model_factory=model_factory,
        batches=batches, loss_fn=loss_fn, checkpoint_path=checkpoint_path, manifest_path=manifest_path,
        provenance=provenance, device=device, teacher=teacher, teacher_hash=teacher_hash,
    )


def train_paired_fusion_fixture_only(*, rolling_kwargs: Mapping[str, Any], distill_kwargs: Mapping[str, Any]) -> tuple[FixedTrainingResult, FixedTrainingResult]:
    """Test-only arbitrary-injection paired trainer."""
    rolling = train_rolling_fixture_only(**dict(rolling_kwargs))
    distill = train_rf_distill_fixture_only(**dict(distill_kwargs))
    validate_pair_lineage(rolling.manifest, distill.manifest)
    if Path(rolling_kwargs["checkpoint_path"]).resolve() == Path(distill_kwargs["checkpoint_path"]).resolve():
        raise ArtifactError("Rolling and RF-distillation must publish separate student checkpoints.")
    return rolling, distill
