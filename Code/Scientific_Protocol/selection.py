"""Plan-1 broad/shortlist selection and final budget derivation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .artifacts import ArtifactError, canonical_json_bytes, sha256_json, utc_now
from .bootstrap import BootstrapProvenance, aggregate_bootstrap_by_year, aggregate_equal_year, bootstrap_standard_error
from .constants import BOOTSTRAP_REPLICATES, LOCKED_SEARCH_SPACES, PROTOCOL_ID, SCHEMA_VERSION


def locked_search_space_for_family(model_family: str) -> dict[str, Any]:
    key = "fusion" if model_family == "fusion_shared" else model_family
    if key.startswith("minakawa_"):
        variant = key.removeprefix("minakawa_")
        return {
            **dict(LOCKED_SEARCH_SPACES["minakawa_common"]),
            **dict(LOCKED_SEARCH_SPACES[f"minakawa_{variant}"]),
        }
    if key not in LOCKED_SEARCH_SPACES:
        raise ArtifactError(f"No locked search space for {model_family}.")
    return dict(LOCKED_SEARCH_SPACES[key])


@dataclass(frozen=True)
class BroadTrialRecord:
    trial_id: str
    trial_number: int
    config: Mapping[str, Any]
    broad_score: float | None
    state: str
    full_trajectory_complete: bool
    pruned: bool = False
    feasible: bool = True
    validation_loss_mean: float | None = None
    validation_loss_std: float | None = None
    worst_validation_loss: float | None = None
    infeasibility_count: int = 0

    @property
    def config_hash(self) -> str:
        return sha256_json(dict(self.config))


def _is_completed(record: BroadTrialRecord) -> bool:
    return (
        record.state.upper() in {"COMPLETE", "COMPLETED"}
        and bool(record.full_trajectory_complete)
        and not bool(record.pruned)
        and bool(record.feasible)
        and int(record.infeasibility_count) == 0
        and record.broad_score is not None
        and np.isfinite(record.broad_score)
    )


def select_top_five_completed(
    records: Iterable[BroadTrialRecord],
) -> dict[str, Any]:
    records = tuple(records)
    completed = [record for record in records if _is_completed(record)]

    if len(completed) < 5:
        raise ArtifactError(
            f"Need five fully completed broad trials; found {len(completed)}."
        )

    ranked = sorted(
        completed,
        key=lambda item: (
            item.broad_score,
            float(item.worst_validation_loss) if item.worst_validation_loss is not None else math.inf,
            item.trial_number,
            item.trial_id,
        ),
    )

    chosen: list[BroadTrialRecord] = []
    chosen_hashes: set[str] = set()
    duplicate_config_trials: set[str] = set()

    for record in ranked:
        config_hash = record.config_hash

        if config_hash in chosen_hashes:
            duplicate_config_trials.add(record.trial_id)
            continue

        chosen.append(record)
        chosen_hashes.add(config_hash)

        if len(chosen) == 5:
            break

    if len(chosen) < 5:
        raise ArtifactError(
            "Need five unique fully completed broad configurations; "
            f"found {len(chosen)} unique configurations among "
            f"{len(completed)} completed trials."
        )

    return {
        "schema_version": "shortlist_v1",
        "selection_rule": (
            "five_unique_fully_completed_broad_configurations_only"
        ),
        "trial_ids": [item.trial_id for item in chosen],
        "config_hashes": [item.config_hash for item in chosen],
        "broad_scores": [
            float(item.broad_score) for item in chosen
        ],
        "excluded_trials": [
            {
                "trial_id": item.trial_id,
                "state": item.state,
                "pruned": item.pruned,
                "full_trajectory_complete": (
                    item.full_trajectory_complete
                ),
                "reason": (
                    "duplicate_configuration"
                    if item.trial_id in duplicate_config_trials
                    else "not_selected_or_not_fully_completed"
                ),
            }
            for item in records
            if item not in chosen
        ],
        "selected_seed": None,
    }


def stability_summary(validation_losses: Sequence[float]) -> dict[str, float | int]:
    """Locked Tower-A/B HPO statistic using population standard deviation."""
    values = np.asarray(validation_losses, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ArtifactError("Stability ranking requires one or more finite validation losses.")
    mean = float(values.mean())
    std = float(values.std(ddof=0))
    return {
        "mean_validation_loss": mean,
        "validation_loss_std": std,
        "stability_score": float(mean + 0.5 * std),
        "worst_validation_loss": float(values.max()),
        "feasible_evaluation_count": int(values.size),
    }


def select_stable_candidate(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Select a feasible Tower-A/B candidate by locked stability ordering."""
    ranked = []
    for candidate in candidates:
        if not bool(candidate.get("feasible", True)):
            continue
        try:
            summary = stability_summary(candidate["validation_losses"])
        except (KeyError, ArtifactError):
            continue
        ranked.append((candidate, summary))
    if not ranked:
        raise ArtifactError("Every Tower-A/B candidate is infeasible.")
    chosen, summary = min(
        ranked,
        key=lambda row: (
            row[1]["stability_score"],
            row[1]["worst_validation_loss"],
            int(row[0].get("trial_number", 0)),
            str(row[0].get("candidate_id", row[0].get("trial_id", ""))),
        ),
    )
    return {
        "selected_candidate_id": chosen.get("candidate_id", chosen.get("trial_id")),
        "selection_mode": "feasible_mean_plus_0_5_population_std_then_worst_then_trial_order",
        "stability_lambda": 0.5,
        "std_ddof": 0,
        "selected_summary": summary,
        "candidate_summaries": {
            str(candidate.get("candidate_id", candidate.get("trial_id"))): values
            for candidate, values in ranked
        },
    }


def aggregate_shortlist_scores(yearly_scores: Mapping[int, Sequence[float]]) -> dict[str, Any]:
    """Aggregate 3 seeds x 3 years without pooling validation rows."""
    if set(yearly_scores) != {2016, 2017, 2018}:
        raise ArtifactError("Shortlist aggregation requires all three validation years.")
    values = {int(year): np.asarray(scores, dtype=np.float64) for year, scores in yearly_scores.items()}
    if any(array.shape != (3,) or not np.all(np.isfinite(array)) for array in values.values()):
        raise ArtifactError("Shortlist aggregation requires exactly three finite seed scores per year.")
    equal_year_by_seed = np.stack([values[year] for year in (2016, 2017, 2018)], axis=0).mean(axis=0)
    equal_seed_mean = float(equal_year_by_seed.mean())
    return {
        "yearly_scores": {str(year): values[year].tolist() for year in (2016, 2017, 2018)},
        "equal_year_by_seed": equal_year_by_seed.tolist(),
        "equal_seed_mean": equal_seed_mean,
        "selected_seed": None,
    }


def derive_final_epoch(selected_epochs: Sequence[int], *, interval: int, maximum_epoch: int,
                       require_nine: bool = True) -> int:
    epochs = tuple(int(epoch) for epoch in selected_epochs)
    if require_nine and len(epochs) != 9:
        raise ArtifactError("Neural final epoch derivation requires exactly nine fold/seed epochs.")
    if not epochs or any(epoch < 1 or epoch > maximum_epoch for epoch in epochs):
        raise ArtifactError("Selected epoch is outside the fixed model budget.")
    if interval < 1 or maximum_epoch < interval:
        raise ValueError("Invalid checkpoint interval or maximum epoch.")
    median = float(np.median(np.asarray(epochs, dtype=np.float64)))
    # Half ties upward, including exact .5 interval positions.
    rounded = int(math.floor(median / interval + 0.5) * interval)
    return int(min(max(interval, rounded), maximum_epoch))


def effective_rf_feature_count(max_features: float | str, total_feature_count: int) -> int:
    n_features = int(total_feature_count)
    if n_features < 1:
        raise ValueError("RF feature schema must contain at least one feature.")
    if isinstance(max_features, str):
        if max_features != "sqrt":
            raise ArtifactError(f"Unsupported RF max_features value: {max_features!r}")
        return max(1, int(math.sqrt(n_features)))
    fraction = float(max_features)
    if not 0 < fraction <= 1:
        raise ArtifactError("RF numeric max_features must be in (0, 1].")
    # sklearn's numeric max_features contract uses floor with a minimum of 1.
    return max(1, int(fraction * n_features))


def _rf_simplicity_key(config: Mapping[str, Any], total_feature_count: int) -> tuple[Any, ...]:
    depth = config.get("max_depth")
    finite_depth_key = (1, math.inf) if depth is None else (0, int(depth))
    max_samples = config.get("max_samples")
    max_samples_key = float(max_samples) if max_samples is not None else math.inf
    return (
        -int(config["min_samples_leaf"]), finite_depth_key,
        effective_rf_feature_count(config["max_features"], total_feature_count),
        -int(config["min_samples_split"]), max_samples_key,
    )


def select_rf_shortlist(candidates: Sequence[Mapping[str, Any]], *, total_feature_count: int) -> dict[str, Any]:
    if not candidates:
        raise ArtifactError("RF shortlist is empty.")
    normalized = []
    for item in candidates:
        if not item.get("completed", False) or item.get("selected_seed") is not None:
            raise ArtifactError("RF shortlist contains incomplete or seed-selected candidate.")
        point = float(item["point_score"])
        reps = np.asarray(item["bootstrap_replicates"], dtype=np.float64)
        provenance = item.get("bootstrap_provenance")
        if not provenance:
            raise ArtifactError("RF shortlist candidate lacks bootstrap plan provenance.")
        BootstrapProvenance(
            str(provenance.get("bootstrap_plan_id", "")), str(provenance.get("ordered_universe_hash", "")),
            str(provenance.get("validation_fold", "")), str(provenance.get("condition", "rf")),
            int(provenance.get("seed", 42)), int(provenance.get("replicate_count", -1)),
        ).validate(reps)
        normalized.append((item, point, reps, bootstrap_standard_error(reps)))
    unique: dict[bytes, tuple[Any, float, np.ndarray, float]] = {}
    duplicate_candidate_ids: list[Any] = []
    for row in normalized:
        identity = canonical_json_bytes(dict(row[0]["config"]))
        incumbent = unique.get(identity)
        if incumbent is None:
            unique[identity] = row
            continue
        incumbent_key = (
            incumbent[1], int(incumbent[0].get("trial_number", 0)),
            str(incumbent[0].get("candidate_id", "")),
        )
        row_key = (
            row[1], int(row[0].get("trial_number", 0)),
            str(row[0].get("candidate_id", "")),
        )
        duplicate_candidate_ids.append(row[0].get("candidate_id"))
        if row_key < incumbent_key:
            unique[identity] = row
    normalized = list(unique.values())
    best = min(normalized, key=lambda row: (row[1], int(row[0].get("trial_number", 0)), str(row[0].get("candidate_id", ""))))
    threshold = best[1] + 2.0 * best[3]
    qualifying = [row for row in normalized if row[1] <= threshold]
    chosen = min(
        qualifying,
        key=lambda row: (_rf_simplicity_key(row[0]["config"], total_feature_count),
                         int(row[0].get("trial_number", 0)), str(row[0].get("candidate_id", ""))),
    )
    return {
        "selection_mode": "completed_three_seed_shortlist_best_plus_2se_then_simplicity",
        "best_candidate_id": best[0].get("candidate_id"),
        "best_point_score": best[1],
        "best_bootstrap_se": best[3],
        "threshold": threshold,
        "qualifying_candidate_ids": [row[0].get("candidate_id") for row in qualifying],
        "effective_feature_counts": {
            str(row[0].get("candidate_id")): effective_rf_feature_count(row[0]["config"]["max_features"], total_feature_count)
            for row in normalized
        },
        "simplicity_keys": {
            str(row[0].get("candidate_id")): list(_rf_simplicity_key(row[0]["config"], total_feature_count))
            for row in qualifying
        },
        "selected_candidate_id": chosen[0].get("candidate_id"),
        "selected_seed": None,
        "duplicate_candidate_ids": duplicate_candidate_ids,
    }


def shared_module_parameter_count(named_tensors: Mapping[str, Any], *, tower_prefixes: Sequence[str] = ("tower",)) -> dict[str, Any]:
    breakdown: dict[str, int] = {}
    for name, tensor in named_tensors.items():
        if any(str(name).startswith(prefix) for prefix in tower_prefixes):
            continue
        if hasattr(tensor, "numel"):
            count = int(tensor.numel())
        elif hasattr(tensor, "size"):
            count = int(np.prod(tuple(tensor.size())))
        else:
            count = int(np.asarray(tensor).size)
        module = str(name).split(".", 1)[0]
        breakdown[module] = breakdown.get(module, 0) + count
    return {"total": int(sum(breakdown.values())), "breakdown": dict(sorted(breakdown.items()))}


def validate_fusion_pairing(pair: Mapping[str, Mapping[str, Any]]) -> None:
    if set(pair) != {"rolling", "rf_distill"}:
        raise ArtifactError("Fusion pair must contain rolling and rf_distill conditions.")
    required = {"initial_student_state_hash", "tower_bundle_hash", "sampler_plan_hash", "pairing_lineage_id"}
    rolling = pair["rolling"]
    distill = pair["rf_distill"]
    if not required <= set(rolling) or not required <= set(distill):
        raise ArtifactError("Fusion pairing metadata is incomplete.")
    for field in required:
        if not rolling[field] or rolling[field] != distill[field]:
            raise ArtifactError(f"Fusion pairing mismatch in {field}.")
    if rolling.get("pairing_validation_status") != "validated":
        raise ArtifactError("Rolling Fusion pairing is not validated.")
    if distill.get("pairing_validation_status") != "validated":
        raise ArtifactError("RF-distill Fusion pairing is not validated.")


@dataclass(frozen=True)
class FusionCandidate:
    candidate_id: str
    rolling_point: float
    distill_point: float
    rolling_replicates: np.ndarray
    distill_replicates: np.ndarray
    shared_parameter_count: int
    tie_tuple: tuple[Any, ...]
    pairing: Mapping[str, Mapping[str, Any]]
    trial_number: int = 0
    completed: bool = True
    rolling_bootstrap_provenance: Mapping[str, Any] | None = None
    distill_bootstrap_provenance: Mapping[str, Any] | None = None

    @property
    def average_point(self) -> float:
        return float((self.rolling_point + self.distill_point) / 2.0)

    @property
    def average_replicates(self) -> np.ndarray:
        rolling = np.asarray(self.rolling_replicates, dtype=np.float64)
        distill = np.asarray(self.distill_replicates, dtype=np.float64)
        if rolling.shape != distill.shape or rolling.ndim != 1 or not np.all(np.isfinite(rolling)) or not np.all(np.isfinite(distill)):
            raise ArtifactError("Fusion paired bootstrap arrays are malformed.")
        if not self.rolling_bootstrap_provenance or not self.distill_bootstrap_provenance:
            raise ArtifactError("Fusion candidate lacks paired bootstrap provenance.")
        for provenance, reps, condition in (
            (self.rolling_bootstrap_provenance, rolling, "rolling"),
            (self.distill_bootstrap_provenance, distill, "rf_distill"),
        ):
            BootstrapProvenance(
                str(provenance.get("bootstrap_plan_id", "")), str(provenance.get("ordered_universe_hash", "")),
                str(provenance.get("validation_fold", "")), condition,
                int(provenance.get("seed", 42)), int(provenance.get("replicate_count", -1)),
            ).validate(reps)
        if any(self.rolling_bootstrap_provenance.get(key) != self.distill_bootstrap_provenance.get(key)
               for key in ("bootstrap_plan_id", "ordered_universe_hash", "validation_fold", "seed", "replicate_count")):
            raise ArtifactError("Fusion condition bootstrap arrays do not share compatible plan provenance.")
        return (rolling + distill) / 2.0


def select_fusion_candidate(candidates: Sequence[FusionCandidate]) -> dict[str, Any]:
    if not candidates or not all(candidate.completed for candidate in candidates):
        raise ArtifactError("Fusion selection requires completed paired candidates only.")
    for candidate in candidates:
        validate_fusion_pairing(candidate.pairing)
        # Force validation of both condition-specific arrays before any point
        # comparison or S_joint operation.
        _ = candidate.average_replicates
    best_rolling = min(candidates, key=lambda item: (item.rolling_point, item.trial_number, item.candidate_id))
    best_distill = min(candidates, key=lambda item: (item.distill_point, item.trial_number, item.candidate_id))
    rolling_se = bootstrap_standard_error(best_rolling.rolling_replicates)
    distill_se = bootstrap_standard_error(best_distill.distill_replicates)
    s_rolling = {item.candidate_id for item in candidates if item.rolling_point <= best_rolling.rolling_point + 2 * rolling_se}
    s_distill = {item.candidate_id for item in candidates if item.distill_point <= best_distill.distill_point + 2 * distill_se}
    s_joint = s_rolling & s_distill
    common = {
        "s_rolling": sorted(s_rolling), "s_distill": sorted(s_distill), "s_joint": sorted(s_joint),
        "rolling_best": best_rolling.candidate_id, "distill_best": best_distill.candidate_id,
        "rolling_best_se": rolling_se, "distill_best_se": distill_se,
    }
    if s_joint:
        theta_a = min((item for item in candidates if item.candidate_id in s_joint),
                      key=lambda item: (item.average_point, item.trial_number, item.candidate_id))
        avg_se = bootstrap_standard_error(theta_a.average_replicates)
        near_tie = {
            item.candidate_id for item in candidates
            if item.candidate_id in s_joint and item.average_point <= theta_a.average_point + 2 * avg_se
        }
        chosen = min((item for item in candidates if item.candidate_id in near_tie),
                     key=lambda item: (item.shared_parameter_count, item.tie_tuple, item.trial_number, item.candidate_id))
        return common | {
            "selection_mode": "S_joint_plus_2se_simplicity",
            "theta_A_star": theta_a.candidate_id,
            "theta_A_star_average_point": theta_a.average_point,
            "theta_A_star_average_se": avg_se,
            "near_tie_candidate_ids": sorted(near_tie),
            "selected_candidate_id": chosen.candidate_id,
            "regrets": None,
        }

    regrets: dict[str, dict[str, float]] = {}
    for item in candidates:
        condition_regrets: dict[str, float] = {}
        for label, point, replicates, best_point, best_replicates in (
            ("rolling", item.rolling_point, item.rolling_replicates, best_rolling.rolling_point, best_rolling.rolling_replicates),
            ("rf_distill", item.distill_point, item.distill_replicates, best_distill.distill_point, best_distill.distill_replicates),
        ):
            delta = np.asarray(replicates, dtype=np.float64) - np.asarray(best_replicates, dtype=np.float64)
            if delta.ndim != 1 or not np.all(np.isfinite(delta)):
                raise ArtifactError("Fusion regret bootstrap delta is malformed.")
            se = bootstrap_standard_error(delta)
            point_difference = float(point - best_point)
            if point_difference == 0 and se == 0:
                regret = 0.0
            elif se == 0 and point_difference > 0:
                regret = math.inf
            elif se == 0:
                regret = 0.0
            else:
                regret = point_difference / se
            condition_regrets[label] = float(regret)
        regrets[item.candidate_id] = condition_regrets
    chosen = min(
        candidates,
        key=lambda item: (max(regrets[item.candidate_id].values()), item.average_point,
                          item.shared_parameter_count, item.tie_tuple, item.trial_number, item.candidate_id),
    )
    return common | {
        "selection_mode": "empty_S_joint_minimax_standardized_regret",
        "theta_A_star": None,
        "theta_A_star_average_point": None,
        "theta_A_star_average_se": None,
        "near_tie_candidate_ids": [],
        "selected_candidate_id": chosen.candidate_id,
        "regrets": {
            candidate_id: {
                condition: (
                    float(value)
                    if np.isfinite(value)
                    else "positive_infinity"
                )
                for condition, value in condition_values.items()
            }
            for candidate_id, condition_values in regrets.items()
        },
    }


def build_selected_configuration(*, model_family: str, selected_parameters: Mapping[str, Any],
                                  shortlist_result: Mapping[str, Any], final_epoch_budget: Any,
                                  seed_manifest: Mapping[str, Any], source_hashes: Mapping[str, str],
                                  data_hashes: Mapping[str, str], fold_hashes: Mapping[str, str],
                                  selected_artifact_sha256: str, git_commit_or_tree_hash: str,
                                  selected_artifact_path: str | None = None,
                                  search_space_version: str = "locked_v1") -> dict[str, Any]:
    """Create the strict Plan-2-facing selected-config record."""
    if model_family == "fusion_shared":
        from .fusion_parameters import normalize_fusion_parameters
        selected_parameters = normalize_fusion_parameters(selected_parameters)
    if selected_artifact_path and any(marker in selected_artifact_path for marker in ("best_params", "Grid_Search", "Weights/")):
        raise ArtifactError("Selected configuration cannot reference legacy output.")
    if seed_manifest.get("selected_seed") is not None:
        raise ArtifactError("Selected configuration cannot select a seed.")
    locked_space = locked_search_space_for_family(model_family)
    if len(shortlist_result.get("trial_ids", ())) != 5 or len(shortlist_result.get("config_hashes", ())) != 5:
        raise ArtifactError("Selected configuration requires a five-trial shortlist.")
    reranking_rows = shortlist_result.get("reranking_rows", shortlist_result.get("seed_fold_rows", ()))
    if len(reranking_rows) != 9:
        raise ArtifactError("Selected configuration requires nine seed/fold reranking rows.")
    return {
        "schema_version": SCHEMA_VERSION, "protocol_version": PROTOCOL_ID,
        "created_at_utc": utc_now(), "producer_command": "Code/Scientific_Protocol/selection.py",
        "git_commit_or_tree_hash": git_commit_or_tree_hash,
        "model_family": model_family, "selected_parameters": dict(selected_parameters),
        "search_space_version": search_space_version,
        "search_space_fingerprint": sha256_json(locked_space),
        "shortlist_result": dict(shortlist_result),
        "broad_trial_reference": {
            "selected_trial_id": shortlist_result.get("selected_trial_id", shortlist_result.get("trial_ids", [None])[0]),
            "config_hash": sha256_json(dict(selected_parameters)),
        },
        "source_hashes": dict(source_hashes), "data_hashes": dict(data_hashes),
        "fold_hashes": dict(fold_hashes), "final_epoch_budget": final_epoch_budget,
        "seed_manifest": dict(seed_manifest), "selected_seed": None, "status": "completed",
        "selected_artifact_sha256": selected_artifact_sha256,
        "selected_artifact_path": selected_artifact_path,
        "production_eligible": True,
        "test_fixture": False,
        "model_interface_version": __import__("Scientific_Protocol.constants", fromlist=["MODEL_INTERFACE_VERSION"]).MODEL_INTERFACE_VERSION,
        "selected_checkpoint_decisions": (
            {
                condition: list(rows)
                for condition, rows in shortlist_result["selected_checkpoint_decisions"].items()
            }
            if isinstance(shortlist_result.get("selected_checkpoint_decisions"), Mapping)
            else list(shortlist_result.get("selected_checkpoint_decisions", reranking_rows))
        ),
        "completion_status": "completed",
    }
