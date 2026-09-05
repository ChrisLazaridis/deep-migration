"""Shared grouped-corridor bootstrap and checkpoint selection."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .artifacts import ArtifactError, atomic_write_json, sha256_array, sha256_json
from .constants import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED


def point_log_mae(pred_log: np.ndarray, true_log: np.ndarray, eligible: np.ndarray | None = None) -> float:
    pred = np.asarray(pred_log, dtype=np.float64)
    truth = np.asarray(true_log, dtype=np.float64)
    if pred.shape != truth.shape:
        raise ValueError("Prediction and truth shapes differ.")
    mask = np.isfinite(pred) & np.isfinite(truth)
    if eligible is not None:
        mask &= np.asarray(eligible, dtype=bool)
    if not mask.any():
        raise ArtifactError("Log MAE has no finite eligible rows.")
    return float(np.mean(np.abs(pred[mask] - truth[mask])))


@dataclass(frozen=True)
class BootstrapPlan:
    ordered_corridors: tuple[str, ...]
    sampled_positions: np.ndarray
    seed: int = BOOTSTRAP_SEED
    replicates: int = BOOTSTRAP_REPLICATES
    universe_hash: str = ""
    plan_hash: str = ""
    validation_fold: str = ""
    metric_universe_row_count: int = 0

    def __post_init__(self) -> None:
        sample = np.asarray(self.sampled_positions, dtype=np.int64)
        if sample.ndim != 2 or sample.shape[0] != self.replicates or sample.shape[1] != len(self.ordered_corridors):
            raise ArtifactError("Bootstrap sampled positions have invalid shape.")
        if len(set(self.ordered_corridors)) != len(self.ordered_corridors) or not self.ordered_corridors:
            raise ArtifactError("Bootstrap corridor universe must be ordered and unique.")
        if np.any(sample < 0) or np.any(sample >= len(self.ordered_corridors)):
            raise ArtifactError("Bootstrap sampled position is outside corridor universe.")
        expected_universe = sha256_json({"corridors": list(self.ordered_corridors)})
        expected_plan = sha256_json({
            "ordered_corridors": list(self.ordered_corridors),
            "sampled_positions_hash": sha256_array(sample),
            "seed": self.seed,
            "replicates": self.replicates,
            "universe_hash": self.universe_hash or expected_universe,
            "validation_fold": self.validation_fold,
            "metric_universe_row_count": self.metric_universe_row_count or len(self.ordered_corridors),
        })
        if self.universe_hash and self.universe_hash != expected_universe:
            raise ArtifactError("Bootstrap universe hash mismatch.")
        if self.plan_hash and self.plan_hash != expected_plan:
            raise ArtifactError("Bootstrap plan hash mismatch.")
        if self.metric_universe_row_count not in {0, len(self.ordered_corridors)}:
            raise ArtifactError("Bootstrap metric-universe row count is inconsistent.")

    @classmethod
    def create(cls, corridors: Sequence[str], *, seed: int = BOOTSTRAP_SEED,
               replicates: int = BOOTSTRAP_REPLICATES, validation_fold: str = "",
               metric_universe_row_count: int | None = None) -> "BootstrapPlan":
        ordered = tuple(dict.fromkeys(str(corridor) for corridor in corridors))
        if not ordered:
            raise ArtifactError("Cannot bootstrap an empty corridor universe.")
        row_count = (
            len(ordered)
            if metric_universe_row_count is None
            else int(metric_universe_row_count)
        )
        if row_count != len(ordered):
            raise ArtifactError(
                "A single-year Plan-1 metric universe must contain one row per ordered corridor."
            )
        rng = np.random.default_rng(int(seed))
        sampled = rng.integers(0, len(ordered), size=(int(replicates), len(ordered)), dtype=np.int64)
        universe_hash = sha256_json({"corridors": list(ordered)})
        plan_hash = sha256_json({
            "ordered_corridors": list(ordered),
            "sampled_positions_hash": sha256_array(sampled),
            "seed": int(seed), "replicates": int(replicates), "universe_hash": universe_hash,
            "validation_fold": str(validation_fold),
            "metric_universe_row_count": row_count,
        })
        return cls(
            ordered, sampled, int(seed), int(replicates), universe_hash, plan_hash,
            str(validation_fold), row_count,
        )

    @property
    def plan_id(self) -> str:
        return self.plan_hash

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "bootstrap_plan_v1",
            "ordered_corridors": list(self.ordered_corridors),
            "sampled_positions_shape": list(self.sampled_positions.shape),
            "sampled_positions_hash": sha256_array(self.sampled_positions),
            "seed": self.seed,
            "replicates": self.replicates,
            "universe_hash": self.universe_hash,
            "plan_hash": self.plan_hash,
            "validation_fold": self.validation_fold,
            "metric_universe_row_count": self.metric_universe_row_count,
        }

    def save(self, npz_path: Path | str, json_path: Path | str) -> None:
        npz_destination = Path(npz_path)
        npz_destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix=f".{npz_destination.name}.", dir=npz_destination.parent)
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, sampled_positions=self.sampled_positions)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, npz_destination)
        finally:
            temporary.unlink(missing_ok=True)
        atomic_write_json(json_path, self.to_dict())

    @classmethod
    def load(cls, npz_path: Path | str, json_path: Path | str) -> "BootstrapPlan":
        metadata = __import__("json").loads(Path(json_path).read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as loaded:
            sampled = np.asarray(loaded["sampled_positions"], dtype=np.int64)
        return cls(
            ordered_corridors=tuple(metadata["ordered_corridors"]), sampled_positions=sampled,
            seed=int(metadata["seed"]), replicates=int(metadata["replicates"]),
            universe_hash=str(metadata["universe_hash"]), plan_hash=str(metadata["plan_hash"]),
            validation_fold=str(metadata.get("validation_fold", "")),
            metric_universe_row_count=int(
                metadata.get("metric_universe_row_count", len(metadata["ordered_corridors"]))
            ),
        )


def metric_corridor_universe(scoring: object) -> tuple[str, ...]:
    """Return the ordered universe only after the scorer establishes eligibility."""
    eligible = np.asarray(getattr(scoring, "metric_eligible"), dtype=bool)
    rows, cols = np.where(eligible)
    corridors = tuple(f"{int(src)}->{int(dst)}" for src, dst in zip(rows, cols))
    if not corridors:
        raise ArtifactError("Fold has no metric-eligible validation corridors.")
    return corridors


def load_or_create_metric_plan(
    scoring: object,
    *,
    fold_id: str,
    root: Path | str | None = None,
) -> BootstrapPlan:
    """Create/reuse the canonical plan for the exact scored universe.

    Prediction eligibility is intentionally not accepted by this API.  The
    caller must first materialize predictions and open the scoring capability.
    """
    corridors = metric_corridor_universe(scoring)
    candidate = BootstrapPlan.create(
        corridors,
        validation_fold=str(fold_id),
        metric_universe_row_count=len(corridors),
    )
    if root is None:
        return candidate
    directory = Path(root) / str(fold_id)
    npz_path = directory / f"{candidate.universe_hash}.npz"
    json_path = directory / f"{candidate.universe_hash}.json"
    if npz_path.exists() or json_path.exists():
        if not (npz_path.exists() and json_path.exists()):
            raise ArtifactError("Canonical bootstrap plan is only partially present.")
        existing = BootstrapPlan.load(npz_path, json_path)
        if (
            existing.plan_id != candidate.plan_id
            or existing.universe_hash != candidate.universe_hash
            or existing.validation_fold != candidate.validation_fold
            or existing.metric_universe_row_count != candidate.metric_universe_row_count
        ):
            raise ArtifactError("Persisted bootstrap plan differs from canonical fold plan.")
        return existing
    candidate.save(npz_path, json_path)
    return candidate


@dataclass(frozen=True)
class BootstrapProvenance:
    """Metadata required before replicate arrays may be paired or averaged."""

    plan_id: str
    ordered_universe_hash: str
    validation_fold: str
    condition: str
    seed: int
    replicate_count: int = BOOTSTRAP_REPLICATES

    def validate(self, replicates: Sequence[float]) -> None:
        values = np.asarray(replicates, dtype=np.float64)
        if not self.plan_id or not self.ordered_universe_hash or not self.validation_fold or not self.condition:
            raise ArtifactError("Bootstrap provenance is incomplete.")
        if int(self.replicate_count) != BOOTSTRAP_REPLICATES or values.shape != (BOOTSTRAP_REPLICATES,):
            raise ArtifactError("Plan-1 bootstrap arrays must contain exactly 500 replicates.")
        if not np.all(np.isfinite(values)):
            raise ArtifactError("Bootstrap replicates must be finite.")

    def to_dict(self) -> dict[str, object]:
        return {
            "bootstrap_plan_id": self.plan_id,
            "ordered_universe_hash": self.ordered_universe_hash,
            "validation_fold": self.validation_fold,
            "condition": self.condition,
            "seed": int(self.seed),
            "replicate_count": int(self.replicate_count),
        }


def aggregate_shortlist_bootstrap(records: Mapping[tuple[int, int], Mapping[str, object]]) -> dict[str, object]:
    """Aggregate 3 seeds x 3 years only after provenance compatibility checks."""
    expected_keys = {(year, seed) for year in (2016, 2017, 2018) for seed in (11, 42, 73)}
    if set(records) != expected_keys:
        raise ArtifactError("Shortlist bootstrap aggregation requires all 3 years x 3 seeds.")
    by_year: dict[int, list[np.ndarray]] = {year: [] for year in (2016, 2017, 2018)}
    metadata_by_year: dict[int, tuple[str, str, str, str]] = {}
    for (year, seed), record in records.items():
        reps = np.asarray(record.get("replicates"), dtype=np.float64)
        provenance = BootstrapProvenance(
            str(record.get("bootstrap_plan_id", "")), str(record.get("ordered_universe_hash", "")),
            str(record.get("validation_fold", "")), str(record.get("condition", "")), int(record.get("seed", seed)),
            int(record.get("replicate_count", -1)),
        )
        provenance.validate(reps)
        if provenance.seed != seed:
            raise ArtifactError("Bootstrap seed metadata does not match shortlist key.")
        identity = (provenance.plan_id, provenance.ordered_universe_hash, provenance.validation_fold, provenance.condition)
        if year in metadata_by_year and metadata_by_year[year] != identity:
            raise ArtifactError("Seed bootstrap arrays for a validation year use incompatible plans/universes.")
        metadata_by_year[year] = identity
        by_year[year].append(reps)
    year_replicates = {year: np.mean(np.stack(values), axis=0) for year, values in by_year.items()}
    aggregate = np.mean(np.stack([year_replicates[year] for year in (2016, 2017, 2018)]), axis=0)
    return {
        "replicates": aggregate,
        "replicate_count": BOOTSTRAP_REPLICATES,
        "years": [2016, 2017, 2018],
        "seeds": [11, 42, 73],
        "year_metadata": {str(year): list(metadata_by_year[year]) for year in (2016, 2017, 2018)},
    }

def _corridor_indices(corridor_ids: Sequence[str], plan: BootstrapPlan) -> list[np.ndarray]:
    values = np.asarray([str(value) for value in corridor_ids], dtype=object)
    if set(values.tolist()) != set(plan.ordered_corridors):
        raise ArtifactError("Rows do not match the bootstrap corridor universe.")
    return [np.flatnonzero(values == corridor) for corridor in plan.ordered_corridors]


def grouped_bootstrap(values: Sequence[float], corridor_ids: Sequence[str], *, plan: BootstrapPlan | None = None,
                      seed: int = BOOTSTRAP_SEED, replicates: int = BOOTSTRAP_REPLICATES) -> np.ndarray:
    """Resample complete corridors, preserving every row within a corridor.

    Repeated corridor rows remain together and are included with the sampled
    corridor multiplicity.  This is not an iid row bootstrap.
    """
    observations = np.asarray(values, dtype=np.float64).reshape(-1)
    corridors = [str(value) for value in corridor_ids]
    if len(observations) != len(corridors):
        raise ValueError("Values and corridor IDs have different lengths.")
    if not np.all(np.isfinite(observations)):
        raise ArtifactError("Bootstrap values contain non-finite observations.")
    if plan is None:
        plan = BootstrapPlan.create(corridors, seed=seed, replicates=replicates)
    groups = _corridor_indices(corridors, plan)
    output = np.empty(plan.replicates, dtype=np.float64)
    for replicate, positions in enumerate(plan.sampled_positions):
        selected = np.concatenate([groups[int(position)] for position in positions])
        output[replicate] = float(observations[selected].mean())
    return output


def bootstrap_standard_error(replicates: Sequence[float]) -> float:
    values = np.asarray(replicates, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ArtifactError("Bootstrap replicate array must be finite and contain at least two values.")
    return float(np.std(values, ddof=1))


@dataclass(frozen=True)
class CheckpointScore:
    epoch: int
    point_log_mae: float
    bootstrap_replicates: np.ndarray
    bootstrap_se: float
    plan_id: str
    ledger_hash: str | None = None

    def __post_init__(self) -> None:
        if int(self.epoch) < 1 or not np.isfinite(self.point_log_mae):
            raise ArtifactError("Invalid checkpoint score.")
        if not np.isfinite(self.bootstrap_se) or self.bootstrap_se < 0:
            raise ArtifactError("Invalid checkpoint bootstrap SE.")


def score_checkpoint(epoch: int, pred_log: Sequence[float], true_log: Sequence[float], corridor_ids: Sequence[str],
                     *, plan: BootstrapPlan, eligible: Sequence[bool] | None = None,
                     ledger_hash: str | None = None) -> CheckpointScore:
    pred = np.asarray(pred_log, dtype=np.float64)
    truth = np.asarray(true_log, dtype=np.float64)
    mask = np.isfinite(pred) & np.isfinite(truth)
    if eligible is not None:
        mask &= np.asarray(eligible, dtype=bool)
    if not mask.any():
        raise ArtifactError("Checkpoint has no eligible finite validation rows.")
    values = np.abs(pred[mask] - truth[mask])
    corridors = np.asarray(corridor_ids, dtype=object)[mask].tolist()
    replicates = grouped_bootstrap(values, corridors, plan=plan)
    return CheckpointScore(int(epoch), float(values.mean()), replicates, bootstrap_standard_error(replicates), plan.plan_id, ledger_hash)


@dataclass(frozen=True)
class CheckpointSelection:
    chosen_epoch: int
    minimum_epoch: int
    minimum_point_log_mae: float
    minimum_bootstrap_se: float
    threshold: float
    candidate_epochs: tuple[int, ...]


def select_earliest_bootstrap_2se(scores: Iterable[CheckpointScore]) -> CheckpointSelection:
    values = sorted(tuple(scores), key=lambda score: (score.epoch, score.point_log_mae))
    if not values or len({score.epoch for score in values}) != len(values):
        raise ArtifactError("Checkpoint scores must be non-empty with unique epochs.")
    minimum = min(values, key=lambda score: (score.point_log_mae, score.epoch))
    threshold = minimum.point_log_mae + 2.0 * minimum.bootstrap_se
    candidates = tuple(score.epoch for score in values if score.point_log_mae <= threshold)
    if not candidates:
        raise ArtifactError("No checkpoint satisfies the plus-2-SE rule.")
    return CheckpointSelection(
        chosen_epoch=min(candidates), minimum_epoch=minimum.epoch,
        minimum_point_log_mae=minimum.point_log_mae, minimum_bootstrap_se=minimum.bootstrap_se,
        threshold=threshold, candidate_epochs=candidates,
    )


def aggregate_equal_year(year_scores: Mapping[int, float]) -> float:
    if set(year_scores) != {2016, 2017, 2018}:
        raise ArtifactError("Primary objective requires exactly validation years 2016, 2017, 2018.")
    values = np.asarray([year_scores[year] for year in (2016, 2017, 2018)], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ArtifactError("Equal-year aggregation contains non-finite score.")
    return float(values.mean())


def aggregate_bootstrap_by_year(replicates_by_year: Mapping[int, Sequence[float]]) -> np.ndarray:
    if set(replicates_by_year) != {2016, 2017, 2018}:
        raise ArtifactError("Bootstrap equal-year aggregation requires all three validation years.")
    arrays = [np.asarray(replicates_by_year[year], dtype=np.float64) for year in (2016, 2017, 2018)]
    if any(array.ndim != 1 or array.size == 0 for array in arrays):
        raise ArtifactError("Malformed yearly bootstrap arrays.")
    if len({array.size for array in arrays}) != 1 or not all(np.all(np.isfinite(array)) for array in arrays):
        raise ArtifactError("Yearly bootstrap arrays must have equal finite lengths.")
    return np.mean(np.stack(arrays, axis=0), axis=0)


def checkpoint_epochs(maximum_epoch: int, interval: int) -> tuple[int, ...]:
    if maximum_epoch < 1 or interval < 1:
        raise ValueError("Checkpoint maximum and interval must be positive.")
    epochs = [1, *range(interval, maximum_epoch + 1, interval)]
    if epochs[-1] != maximum_epoch:
        epochs.append(maximum_epoch)
    return tuple(dict.fromkeys(epochs))
