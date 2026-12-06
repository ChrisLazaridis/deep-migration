"""Immutable Plan-1 protocol constants and search contracts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Mapping

PROTOCOL_ID = "oecd_temporal_migration_hpo_v2"
SCHEMA_VERSION = "scientific_hpo_schema_v2"
MODEL_INTERFACE_VERSION = "scientific_hpo_model_interface_v2"

START_YEAR = 1995
OUTER_TEST_YEARS = tuple(range(2019, 2024))
DEVELOPMENT_YEARS = (2016, 2017, 2018)
SAMPLER_SEED = 20260723
BROAD_MODEL_SEED = 42
SHORTLIST_SEEDS = (11, 42, 73)
# Reserved for Plan 2.  Plan-1 execution must reject these values.
FINAL_REPORTING_SEEDS = (101, 202, 303, 404, 505)
BOOTSTRAP_SEED = 314159
BOOTSTRAP_REPLICATES = 500


@dataclass(frozen=True, order=True)
class DevelopmentFold:
    """One expanding-origin development fold."""

    fold_id: str
    train_end_year: int
    validation_year: int

    @property
    def allowed_end_year(self) -> int:
        return self.validation_year

    @property
    def train_years(self) -> tuple[int, ...]:
        return tuple(range(START_YEAR, self.train_end_year + 1))


DEVELOPMENT_FOLDS = (
    DevelopmentFold("fold_2016", 2015, 2016),
    DevelopmentFold("fold_2017", 2016, 2017),
    DevelopmentFold("fold_2018", 2017, 2018),
)


@dataclass(frozen=True)
class TunerContract:
    key: str
    broad_trials: int
    max_epochs: int | None
    checkpoint_interval: int | None
    no_prune_before_epoch: int = 0


TUNER_CONTRACTS = MappingProxyType(
    {
        "tower_a": TunerContract("tower_a", 50, 200, 5),
        "tower_b": TunerContract("tower_b", 50, 100, 5),
        "tower_c": TunerContract("tower_c", 50, 200, 5),
        "minakawa_ggae_gravity": TunerContract(
            "minakawa_ggae_gravity", 40, 1000, 10, 100
        ),
        "minakawa_mlp_paper": TunerContract(
            "minakawa_mlp_paper", 40, 1000, 10, 100
        ),
        "minakawa_mlp_rich": TunerContract(
            "minakawa_mlp_rich", 40, 1000, 10, 100
        ),
        "random_forest": TunerContract("random_forest", 100, None, None),
        "fusion": TunerContract("fusion", 30, 200, 5),
    }
)


def _cat(*values: Any) -> dict[str, Any]:
    return {"kind": "categorical", "values": list(values)}


def _float(low: float, high: float, *, log: bool = False) -> dict[str, Any]:
    return {"kind": "float", "low": float(low), "high": float(high), "log": bool(log)}


def _locked_spaces() -> dict[str, dict[str, dict[str, Any]]]:
    """Return the locked parameter spaces for model-family candidates."""
    # 1. Define individual tower, benchmark, and Fusion distributions.
    spaces = {
        "tower_a": {
            "hidden_dim": _cat(64, 128, 256), "output_dim": _cat(16, 32, 64),
            "gat_heads": _cat(4, 8), "layers": _cat(2, 3),
            "dropout": _float(0.10, 0.40), "residual_alpha": _float(0.15, 0.45),
            "projector_dim": _cat(128, 256, 512), "lr": _float(3e-4, 3e-3, log=True),
            "weight_decay": _float(1e-7, 1e-4, log=True),
            "augmentation_noise": _float(0.05, 0.30), "edge_dropout": _float(0.05, 0.30),
            "vicreg_similarity": _float(10, 30), "vicreg_variance": _float(10, 30),
            "vicreg_covariance": _float(1, 25), "gradient_clip_norm": _cat(0.5, 1.0, 2.0, 5.0),
        },
        "tower_b": {
            "economic_hidden_dim": _cat(4, 8, 16), "conflict_hidden_dim": _cat(4, 8, 16),
            "social_hidden_dim": _cat(4, 8, 16), "sequence_length": _cat(3, 5, 7),
            "dropout": _float(0.00, 0.30), "lr": _float(5e-5, 2e-3, log=True),
            "weight_decay": _float(1e-8, 1e-4, log=True), "batch_size": _cat(2048, 4096),
            "gradient_clip_norm": _cat(0.5, 1.0, 2.0, 5.0),
        },
        "tower_c": {
            "hidden_dim": _cat(16, 32, 64), "sequence_length": _cat(5, 7, 10),
            "dropout": _float(0.10, 0.50), "lr": _float(3e-4, 5e-3, log=True),
            "weight_decay": _float(1e-8, 1e-4, log=True), "batch_size": _cat(2048, 4096, 8192),
            "shock_weight": _float(1.0, 8.0), "reconstruction_weight": _float(0.05, 1.0, log=True),
            # These are deliberately log-uniform.  The regularizers span two
            # orders of magnitude and the Plan-1 search contract specifies
            # multiplicative, not additive, exploration.
            "variance_weight": _float(0.5, 20, log=True),
            "covariance_weight": _float(0.5, 20, log=True),
        },
        "minakawa_common": {
            "encoder_layers": _cat(1, 2), "learning_rate": _float(1e-4, 2e-2, log=True),
            "weight_decay": _float(1e-8, 1e-3, log=True), "dropout": _float(0.00, 0.40),
            "feature_lag": _cat(1), "mlp_depth": _cat(3), "encoder_activation": _cat("relu"),
        },
        "minakawa_ggae_gravity": {"embedding_dim": _cat(1, 4, 8, 16)},
        "minakawa_mlp_paper": {"embedding_dim": _cat(4, 8, 16, 32), "hidden_width": _cat(16, 32, 64, 128)},
        "minakawa_mlp_rich": {"embedding_dim": _cat(8, 16, 32, 64), "hidden_width": _cat(32, 64, 128, 256)},
        "random_forest": {
            "n_estimators": _cat(1000), "criterion": _cat("squared_error"), "bootstrap": _cat(True),
            "max_depth": _cat(8, 12, 16, 24, None), "min_samples_leaf": _cat(1, 2, 4, 8, 16),
            "min_samples_split": _cat(2, 4, 8, 16),
            "max_features": _cat(0.25, 0.50, 0.75, 1.0, "sqrt"),
            "max_samples": _cat(0.60, 0.80, 1.0),
        },
        "fusion_shared": {
            # One invariant Optuna categorical distribution.  ``head_1`` and
            # ``head_2`` are derived fields, never trial parameters.
            "head_geometry": _cat(
                "64x32", "64x64", "128x32", "128x64", "128x128",
                "256x32", "256x64", "256x128",
            ),
            "head_dropout": _float(0.10, 0.40),
            "weight_decay": _float(1e-7, 1e-4, log=True), "cagrad_alpha": _float(0.20, 0.80),
            "auxiliary_absolute_log_coefficient": _float(0.03, 0.30, log=True),
            "burn_in_epochs": _cat(25, 50, 75, 100),
            "tower_a_lr": _float(1e-5, 3e-4, log=True),
            "tower_b_lr": _float(1e-5, 3e-4, log=True),
            "tower_c_lr": _float(1e-5, 3e-4, log=True),
            "fusion_lr": _float(3e-4, 3e-3, log=True),
        },
        "fusion_rf_only": {"kd_coefficient": _float(0.10, 0.70)},
    }
    # 2. Combine shared Fusion search settings with RF distillation settings.
    spaces["fusion"] = {**spaces["fusion_shared"], **spaces["fusion_rf_only"]}
    return spaces


LOCKED_SEARCH_SPACES = MappingProxyType(_locked_spaces())

CHECKPOINT_INTERVALS = MappingProxyType(
    {key: contract.checkpoint_interval for key, contract in TUNER_CONTRACTS.items()}
)
MAX_EPOCHS = MappingProxyType({key: contract.max_epochs for key, contract in TUNER_CONTRACTS.items()})

TOWER_AB_HPO_STABILITY_POLICY = MappingProxyType({
    "numerical_feasibility": "mandatory",
    "score_formula": "mean_validation_loss + 0.5 * validation_loss_std",
    "stability_lambda": 0.5,
    "validation_loss_std": "population_std_ddof_0",
    "broad_model_seed": BROAD_MODEL_SEED,
    "confirmation_seeds": list(SHORTLIST_SEEDS),
    "infeasible_required_fold_or_seed": "disqualifies_candidate",
    "first_tie_break_after_stability_score": "worst_validation_loss",
})


def assert_plan1_seed(seed: int) -> None:
    """Reject Plan-2 final-reporting seeds in all Plan-1 execution paths."""
    if int(seed) not in {BROAD_MODEL_SEED, *SHORTLIST_SEEDS}:
        raise ValueError(
            f"Seed {seed} is not a Plan-1 seed; allowed broad/shortlist seeds are "
            f"{(BROAD_MODEL_SEED, *SHORTLIST_SEEDS)}."
        )
    if int(seed) in FINAL_REPORTING_SEEDS:
        raise ValueError(f"Final reporting seed {seed} is reserved for Plan 2.")


def protocol_manifest_payload(
    *, source_tree_hash: str, node_universe_hash: str, created_at_utc: str,
    producer_command: str = "Code/Tuning/run_hpo.py",
) -> dict[str, Any]:
    """Build the immutable scientific manifest payload.

    The corrected plus-2-SE rule is recorded explicitly so a run cannot be
    confused with the contradictory historical plan wording.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_ID,
        "created_at_utc": created_at_utc,
        "producer_command": producer_command,
        "source_tree_hash": source_tree_hash,
        "node_universe_hash": node_universe_hash,
        "folds": [asdict(fold) | {"allowed_end_year": fold.allowed_end_year} for fold in DEVELOPMENT_FOLDS],
        "prohibited_years": list(OUTER_TEST_YEARS),
        "seed_roles": {
            "optuna_sampler": SAMPLER_SEED,
            "broad_model": BROAD_MODEL_SEED,
            "shortlist_reranking": list(SHORTLIST_SEEDS),
            "reserved_plan2_final_reporting": list(FINAL_REPORTING_SEEDS),
            "bootstrap": BOOTSTRAP_SEED,
        },
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "grouping": "corridor", "se": "sample_ddof_1"},
        "checkpoint_rule": "earliest checkpoint with point <= minimum point + 2 * bootstrap SE(minimum)",
        "checkpoint_rule_correction": "Plan-1 test-strategy minus sign corrected to plus 2 * bootstrap SE; authoritative formula is plus.",
        "tower_ab_hpo_stability_policy": dict(TOWER_AB_HPO_STABILITY_POLICY),
        "fusion_near_tie_rule": "plus_2_se_within_S_joint",
        "search_spaces": {key: dict(value) for key, value in LOCKED_SEARCH_SPACES.items()},
        "budgets": {key: asdict(value) for key, value in TUNER_CONTRACTS.items()},
        "completion_status": "manifested",
    }
