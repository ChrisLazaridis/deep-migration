"""Lightweight, configuration-driven methodology experiment settings."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from Scientific_Protocol.methodology_artifacts import ArtifactError


@dataclass(frozen=True)
class HPOFold:
    fold_id: str
    train_end_year: int
    validation_year: int

    def validate(self) -> None:
        if self.train_end_year >= self.validation_year:
            raise ArtifactError(f"HPO fold {self.fold_id} has no held-out validation year.")


@dataclass(frozen=True)
class ExperimentConfig:
    protocol_name: str
    protocol_version: str
    run_id: str
    data_root: Path
    output_root: Path
    hpo_folds: tuple[HPOFold, ...]
    outer_evaluation_years: tuple[int, ...]
    hpo_trial_budgets: Mapping[str, int]
    broad_seed: int
    confirmation_seeds: tuple[int, ...]
    final_seeds: tuple[int, ...]
    enabled_model_families: tuple[str, ...]
    bootstrap_seed: int
    bootstrap_repetitions: int
    surge_threshold: float
    device: str
    required_data_files: tuple[str, ...] = ()
    stats_n_jobs: int | None = None
    sampler_seed: int = 20260723
    fusion_broad_fold_ids: tuple[str, ...] = ()
    fusion_confirmation_top_k: int = 5

    def validate(self) -> None:
        if not self.run_id:
            raise ArtifactError("Experiment run_id is required.")
        if not self.hpo_folds:
            raise ArtifactError("At least one historical HPO fold is required.")
        if not self.outer_evaluation_years:
            raise ArtifactError("At least one outer evaluation year is required.")
        if tuple(sorted(set(self.outer_evaluation_years))) != self.outer_evaluation_years:
            raise ArtifactError("Outer evaluation years must be sorted and unique.")
        outer = set(self.outer_evaluation_years)
        for fold in self.hpo_folds:
            fold.validate()
            if fold.validation_year in outer or fold.train_end_year in outer:
                raise ArtifactError("HPO folds may not use configured outer evaluation years.")
            if fold.validation_year >= min(self.outer_evaluation_years):
                raise ArtifactError("Historical HPO validation must precede outer evaluation.")
        if not self.final_seeds or len(set(self.final_seeds)) != len(self.final_seeds):
            raise ArtifactError("Final seeds must be non-empty and unique.")
        if self.bootstrap_repetitions < 2:
            raise ArtifactError("Bootstrap repetitions must be at least two.")
        if not 0.0 < self.surge_threshold:
            raise ArtifactError("Surge threshold must be positive.")
        if not self.enabled_model_families:
            raise ArtifactError("At least one model family must be enabled.")
        if any(int(value) < 1 for value in self.hpo_trial_budgets.values()):
            raise ArtifactError("HPO trial budgets must be positive.")
        if int(self.sampler_seed) < 0:
            raise ArtifactError("Optuna sampler seed must be non-negative.")
        if int(self.fusion_confirmation_top_k) < 1:
            raise ArtifactError("Fusion confirmation top-k must be positive.")
        if self.fusion_broad_fold_ids:
            fold_ids = tuple(fold.fold_id for fold in self.hpo_folds)
            if len(set(self.fusion_broad_fold_ids)) != len(self.fusion_broad_fold_ids):
                raise ArtifactError("Fusion broad fold IDs must be unique.")
            missing_folds = sorted(set(self.fusion_broad_fold_ids) - set(fold_ids))
            if missing_folds:
                raise ArtifactError(
                    f"Fusion broad fold IDs are not HPO folds: {missing_folds}"
                )

    def manifest_config(self) -> dict[str, Any]:
        self.validate()
        return {
            "protocol_name": self.protocol_name,
            "protocol_version": self.protocol_version,
            "run_id": self.run_id,
            "input_paths": {"data_root": str(self.data_root)},
            "output_root": str(self.output_root),
            "historical_hpo_folds": [asdict(fold) for fold in self.hpo_folds],
            "outer_evaluation_years": list(self.outer_evaluation_years),
            "seeds": {
                "sampler": self.sampler_seed,
                "broad": self.broad_seed,
                "confirmation": list(self.confirmation_seeds),
                "final": list(self.final_seeds),
            },
            "bootstrap": {
                "seed": self.bootstrap_seed,
                "repetitions": self.bootstrap_repetitions,
            },
            "surge_threshold": self.surge_threshold,
        }


def _require(mapping: Mapping[str, Any], key: str) -> Any:
    if key not in mapping:
        raise ArtifactError(f"Experiment config lacks {key!r}.")
    return mapping[key]


def experiment_config_from_mapping(value: Mapping[str, Any]) -> ExperimentConfig:
    folds = tuple(
        HPOFold(
            fold_id=str(_require(item, "fold_id")),
            train_end_year=int(_require(item, "train_end_year")),
            validation_year=int(_require(item, "validation_year")),
        )
        for item in _require(value, "hpo_folds")
    )
    config = ExperimentConfig(
        protocol_name=str(value.get("protocol_name", "oecd_temporal_migration_methodology")),
        protocol_version=str(value.get("protocol_version", "methodology_v2")),
        run_id=str(_require(value, "run_id")),
        data_root=Path(_require(value, "data_root")),
        output_root=Path(_require(value, "output_root")),
        hpo_folds=folds,
        outer_evaluation_years=tuple(int(year) for year in _require(value, "outer_evaluation_years")),
        hpo_trial_budgets={str(key): int(item) for key, item in _require(value, "hpo_trial_budgets").items()},
        broad_seed=int(_require(value, "broad_seed")),
        confirmation_seeds=tuple(int(seed) for seed in _require(value, "confirmation_seeds")),
        final_seeds=tuple(int(seed) for seed in _require(value, "final_seeds")),
        enabled_model_families=tuple(str(name) for name in _require(value, "enabled_model_families")),
        bootstrap_seed=int(_require(value, "bootstrap_seed")),
        bootstrap_repetitions=int(_require(value, "bootstrap_repetitions")),
        surge_threshold=float(_require(value, "surge_threshold")),
        device=str(_require(value, "device")),
        required_data_files=tuple(str(name) for name in value.get("required_data_files", ())),
        stats_n_jobs=(None if value.get("stats_n_jobs") is None else int(value["stats_n_jobs"])),
        sampler_seed=int(value.get("sampler_seed", 20260723)),
        fusion_broad_fold_ids=tuple(
            str(fold_id) for fold_id in value.get("fusion_broad_fold_ids", ())
        ),
        fusion_confirmation_top_k=int(value.get("fusion_confirmation_top_k", 5)),
    )
    config.validate()
    return config


def load_experiment_config(path: Path | str) -> ExperimentConfig:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Cannot read experiment config: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ArtifactError("Experiment config must be a JSON object.")
    return experiment_config_from_mapping(value)
