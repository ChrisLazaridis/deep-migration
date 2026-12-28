"""Chooses the settings of the tunable models on the validation years.

The error of a forecast is the mean absolute difference in log(1 + flow) over the scored rows.
Models with a `grid` try each of its settings once. All others are searched with Optuna, and
the best few settings are then run again with several seeds.
"""

import dataclasses
import functools
import json
import logging
import operator

import joblib
import numpy as np
import optuna
import polars as pl
from sklearn import metrics

from deep_migration import registry
from deep_migration.models import base

# Seed of every model fitted in the search or the grid.
SEARCH_SEED = 42
# Seeds with which the shortlisted settings are run again.
CONFIRMATION_SEEDS = (11, 42, 73)
# How many of the best trials are run again.
SHORTLIST_SIZE = 5
# Seed of the Optuna sampler.
SAMPLER_SEED = 20260723
# Seed and number of the bootstrap draws behind every standard error.
BOOTSTRAP_SEED = 314159
BOOTSTRAP_REPLICATES = 500
# The chosen number of epochs is a multiple of this, and at least this.
EPOCH_STEP = 10

# Columns of trials.parquet, one row per fit.
FIT_SCHEMA = {
    "stage": pl.String,
    "trial": pl.Int64,
    "settings": pl.String,
    "year": pl.Int64,
    "seed": pl.Int64,
    "epochs": pl.Int64,
    "score": pl.Float64,
}

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class ValidationYear:
    """Everything needed to fit and score one validation year. It is prepared once and reused.

    Attributes:
        year: The year that is forecast.
        train: The training rows.
        rows: The rows to forecast [rows].
        positions: Where the scored rows are among the rows to forecast [n].
        flow: Reported flows of the scored rows [n].
        previous_flow: Flows of the year before of the scored rows [n].
        draws: Positions among the scored rows of every bootstrap draw [replicates, n].
    """

    year: int
    train: pl.DataFrame
    rows: pl.DataFrame
    positions: np.ndarray
    flow: np.ndarray
    previous_flow: np.ndarray
    draws: np.ndarray


@dataclasses.dataclass
class Run:
    """The result of fitting one model for one validation year with one seed.

    Attributes:
        year: The validation year.
        seed: The seed.
        epochs: The chosen number of epochs, or None for models without epochs.
        largest_epochs: The last point at which training could have stopped, or None.
        score: The error at the chosen point. For surge classifiers it is the F1 score.
        replicates: Bootstrap replicates of the error [replicates], or None for surge classifiers.
    """

    year: int
    seed: int
    epochs: int | None
    largest_epochs: int | None
    score: float
    replicates: np.ndarray | None


@dataclasses.dataclass
class Candidate:
    """A shortlisted setting with its results over all validation years and seeds.

    Attributes:
        number: Number of the trial that proposed the settings.
        settings: The constructor arguments.
        score: Mean error of all runs.
        replicates: Bootstrap replicates of the mean error [replicates].
        runs: The `Run` objects behind the score.
    """

    number: int
    settings: dict
    score: float
    replicates: np.ndarray
    runs: list = dataclasses.field(default_factory=list)


def bootstrap_draws(rows):
    """Draw the rows, or corridors, of every bootstrap replicate, with replacement.

    The draws depend only on their number, so all models are compared on the same ones.

    Args:
        rows: Number of rows or corridors n.

    Returns:
        Integer positions [replicates, n].
    """
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    return generator.integers(0, rows, size=(BOOTSTRAP_REPLICATES, rows))  # [replicates, n]


def choose_checkpoint(absolute_errors, draws):
    """Choose the earliest point of training that is about as good as the best one.

    Args:
        absolute_errors: Absolute errors of the scored rows at every point where training could
            stop, earliest first [checkpoints, n].
        draws: Bootstrap positions [replicates, n].

    Returns:
        The index of the first checkpoint whose error is within two standard errors of the smallest
        one, and the bootstrap replicates of its error [replicates].
    """
    errors = absolute_errors.mean(axis=1)  # [checkpoints]
    best = errors.argmin()
    best_replicates = absolute_errors[best][draws].mean(axis=1)  # [replicates]
    limit = errors[best] + 2 * best_replicates.std(ddof=1)
    chosen = int(np.argmax(errors <= limit))
    return chosen, absolute_errors[chosen][draws].mean(axis=1)  # [replicates]


def save_sampler(path, study, trial):
    """Save the state of the sampler after a trial, so that a resumed search suggests the same.

    Args:
        path: Where to write the sampler.
        study: The Optuna study.
        trial: The finished trial. Optuna passes it to every callback, but it is not needed.
    """
    unfinished = path.with_suffix(".unfinished")
    joblib.dump(study.sampler, unfinished)
    unfinished.replace(path)  # so that an interruption never leaves half a file


def shortlist(results):
    """Return the best different settings of a search.

    Args:
        results: One `(value, trial number, settings)` per completed trial.

    Returns:
        Up to `SHORTLIST_SIZE` pairs of `(trial number, settings)`, best first. Of trials with
        equal settings only the best one is kept.
    """
    different = {}
    for _, number, settings in sorted(results, key=operator.itemgetter(0, 1)):
        different.setdefault(json.dumps(settings, sort_keys=True), (number, settings))
    return list(different.values())[:SHORTLIST_SIZE]


def combine_runs(number, settings, runs):
    """Summarise the runs of one setting.

    Args:
        number: Number of the trial that proposed the settings.
        settings: The constructor arguments.
        runs: One `Run` per validation year and seed, grouped by year.

    Returns:
        A `Candidate`. Its replicates are averaged over the seeds of each year, then over years.
    """
    years = len({run.year for run in runs})
    replicates = np.stack([run.replicates for run in runs])  # [years * seeds, replicates]
    replicates = replicates.reshape(years, -1, replicates.shape[1])  # [years, seeds, replicates]
    replicates = replicates.mean(axis=1).mean(axis=0)  # [replicates]
    score = float(np.mean([run.score for run in runs]))
    return Candidate(number, settings, score, replicates, runs)


def choose_candidate(candidates, complexity):
    """Choose the winner among the shortlisted settings.

    Args:
        candidates: The `Candidate` objects.
        complexity: The `complexity` function of the model class.

    Returns:
        The candidate with the lowest score if complexity is None. Otherwise the simplest one whose
        score is within two standard errors of the lowest. Ties go to the earlier trial.
    """
    ranked = sorted(candidates, key=operator.attrgetter("score", "number"))
    best = ranked[0]
    if complexity(best.settings) is None:
        return best
    limit = best.score + 2 * np.std(best.replicates, ddof=1)
    close = [(complexity(each.settings), each.number, each) for each in ranked if each.score <= limit]
    return min(close)[2]


def final_epochs(runs):
    """Return the number of epochs with which the chosen settings are trained.

    Args:
        runs: The `Run` objects of the chosen settings.

    Returns:
        The median of the chosen epochs, rounded half up to a multiple of `EPOCH_STEP`, at least
        `EPOCH_STEP` and at most the last checkpoint.
    """
    median = np.median([run.epochs for run in runs])
    rounded = int(np.floor(median / EPOCH_STEP + 0.5)) * EPOCH_STEP
    return min(max(rounded, EPOCH_STEP), max(run.largest_epochs for run in runs))


class Tuner:
    """Finds the settings of one tunable model on one dataset and saves them.

    Attributes:
        dataset: The `Dataset`.
        model_name: Name of the model.
        model_class: The registered class of the model.
        device: Where to compute, such as "cpu" or "cuda:0".
    """

    def __init__(self, dataset, model_name, device):
        """Look up the model and check that it can be tuned.

        Args:
            dataset: The `Dataset`.
            model_name: Name of a registered model.
            device: Where to compute, such as "cpu" or "cuda:0".

        Raises:
            ValueError: If there is no such model, or it is not a `base.Tunable`.
        """
        self.dataset = dataset
        self.model_name = model_name
        self.model_class = registry.get_model(model_name)
        self.device = device
        if not issubclass(self.model_class, base.Tunable):
            raise ValueError(f"'{model_name}' cannot be tuned: it has no settings to choose.")
        self._years = []
        self._fits = []

    def tune(self):
        """Choose the settings and write `settings.json` and `trials.parquet` to the run folder.

        A search that was interrupted goes on with the trials that are already finished.

        Returns:
            The chosen constructor arguments, with `epochs` for models that train in epochs.
        """
        folder = registry.run_folder(self.dataset.name, self.model_name)
        folder.mkdir(parents=True, exist_ok=True)

        # 1. Prepare the rows of every validation year once
        self._years = [self._prepare(year) for year in self.dataset.split.validation_years]
        self._fits = []

        # 2. Choose the settings
        if self.model_class.grid:
            settings, runs = self._try_grid()
        else:
            settings, runs = self._confirm(self._search(folder))
        if runs[0].epochs is not None:
            settings = {**settings, "epochs": final_epochs(runs)}

        # 3. Save them with every fit behind the choice
        (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        pl.DataFrame(self._fits, schema=FIT_SCHEMA).write_parquet(folder / "trials.parquet")
        logger.info("%s: chosen settings %s", self.model_name, settings)
        return settings

    def _prepare(self, year):
        """Collect the training, forecast and scored rows of one validation year."""
        rows = self.dataset.forecast_rows(self.model_class, year)
        numbered = rows.select("origin", "destination").with_row_index("position")
        scored = self.dataset.scored_rows(year)
        scored = scored.join(numbered, on=["origin", "destination"], how="left", maintain_order="left")
        return ValidationYear(
            year=year,
            train=self.dataset.training_rows(self.model_class, year),
            rows=rows,
            positions=scored["position"].to_numpy(),  # [n]
            flow=scored["flow"].to_numpy(),  # [n]
            previous_flow=scored["previous_flow"].to_numpy(),  # [n]
            draws=bootstrap_draws(scored.height),  # [replicates, n]
        )

    def _forecast(self, settings, year, seed):
        """Fit one model and forecast the scored rows.

        Args:
            settings: The constructor arguments.
            year: The `ValidationYear`.
            seed: The seed.

        Returns:
            The checkpoints in ascending order, and the forecasts of the scored rows at each of
            them [checkpoints, n].

        Raises:
            FloatingPointError: If any forecast is not finite.
        """
        model = self.model_class(**settings)
        model.device = self.device
        forecasts = model.fit_with_checkpoints(year.train, year.rows, seed)
        checkpoints = sorted(forecasts)
        values = np.stack([forecasts[epochs] for epochs in checkpoints]).astype(np.float64)  # [checkpoints, rows]
        if not np.isfinite(values).all():
            raise FloatingPointError(f"{self.model_name} made a forecast that is not finite for {year.year}.")
        return checkpoints, values[:, year.positions]  # [checkpoints, n]

    def _error_run(self, settings, year, seed):
        """Fit one model and return its `Run`, scored by the error at the chosen checkpoint."""
        checkpoints, forecasts = self._forecast(settings, year, seed)
        absolute_errors = np.abs(base.log_flow(forecasts) - base.log_flow(year.flow))  # [checkpoints, n]
        chosen, replicates = choose_checkpoint(absolute_errors, year.draws)
        score = float(absolute_errors[chosen].mean())
        return Run(year.year, seed, checkpoints[chosen], checkpoints[-1], score, replicates)

    def _surge_run(self, settings, year, seed):
        """Fit one surge classifier and return its `Run`, scored by F1."""
        _, probabilities = self._forecast(settings, year, seed)  # [1, n]
        predicted = probabilities[0] >= base.SURGE_PROBABILITY  # [n]
        surged = base.is_surge(year.flow, year.previous_flow)  # [n]
        score = float(metrics.f1_score(surged, predicted, zero_division=0))
        return Run(year.year, seed, None, None, score, None)

    def _record(self, stage, number, settings, run):
        """Add the row of one fit to the table of trials."""
        self._fits.append(
            {
                "stage": stage,
                "trial": number,
                "settings": json.dumps(settings),
                "year": run.year,
                "seed": run.seed,
                "epochs": run.epochs,
                "score": run.score,
            }
        )

    def _try_grid(self):
        """Run every setting of the grid once.

        Returns:
            The first of the best settings and its `Run` objects, one per validation year. Higher
            scores are better for surge classifiers, lower errors for all other models.
        """
        classifier = issubclass(self.model_class, base.SurgeClassifier)
        run_year = self._surge_run if classifier else self._error_run
        all_runs = []
        scores = []
        for number, settings in enumerate(self.model_class.grid):
            runs = [run_year(settings, year, SEARCH_SEED) for year in self._years]
            for run in runs:
                self._record("grid", number, settings, run)
            all_runs.append(runs)
            scores.append(np.mean([run.score for run in runs]))
            logger.info("%s: grid setting %d scored %.4f", self.model_name, number, scores[-1])
        winner = int(np.argmax(scores) if classifier else np.argmin(scores))
        return dict(self.model_class.grid[winner]), all_runs[winner]

    def _objective(self, trial):
        """Return the mean validation error of the settings of one Optuna trial.

        The settings and fits are stored with the trial, so that a resumed search still has them.

        Raises:
            FloatingPointError: If any forecast is not finite. The trial then counts as failed.
        """
        settings = self.model_class.suggest(trial)
        trial.set_user_attr("settings", settings)
        try:
            runs = [self._error_run(settings, year, SEARCH_SEED) for year in self._years]
        except FloatingPointError:
            trial.set_user_attr("not_finite", True)
            logger.info("%s: trial %d made a forecast that is not finite", self.model_name, trial.number)
            raise
        trial.set_user_attr("fits", [[run.year, run.epochs, run.score] for run in runs])
        value = float(np.mean([run.score for run in runs]))
        logger.info("%s: trial %d has error %.4f", self.model_name, trial.number, value)
        return value

    def _search(self, folder):
        """Run the trials that are still missing.

        Args:
            folder: The run folder, where the study is stored.

        Returns:
            One `(value, trial number, settings)` per completed trial.
        """
        # 1. Open the study, keeping Optuna and its database quiet
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        logging.getLogger("alembic").setLevel(logging.WARNING)
        study = optuna.create_study(
            storage=f"sqlite:///{folder / 'optuna.sqlite3'}",
            study_name="search",
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=SAMPLER_SEED, multivariate=False),
            pruner=optuna.pruners.NopPruner(),
            load_if_exists=True,
        )

        # 2. Run what is missing. A trial cut off by an interruption is not finished and is replaced
        completed = optuna.trial.TrialState.COMPLETE
        finished = [each for each in study.trials if each.state == completed or "not_finite" in each.user_attrs]
        missing = max(self.model_class.trials - len(finished), 0)
        sampler_path = folder / "sampler.joblib"
        if finished and sampler_path.exists():
            study.sampler = joblib.load(sampler_path)
        logger.info("%s: %d trials finished, %d to run", self.model_name, len(finished), missing)
        callbacks = [functools.partial(save_sampler, sampler_path)]
        study.optimize(self._objective, n_trials=missing, catch=(FloatingPointError,), callbacks=callbacks)

        # 3. Read the completed trials, including those of earlier sessions
        results = []
        for trial in study.get_trials(states=[completed]):
            settings = trial.user_attrs["settings"]
            for year, epochs, score in trial.user_attrs["fits"]:
                self._record("search", trial.number, settings, Run(year, SEARCH_SEED, epochs, None, score, None))
            results.append((trial.value, trial.number, settings))
        return results

    def _confirm(self, results):
        """Run the shortlisted settings with several seeds and choose the winner.

        Args:
            results: One `(value, trial number, settings)` per completed trial.

        Returns:
            The winning settings and their `Run` objects.
        """
        candidates = []
        for number, settings in shortlist(results):
            try:
                runs = [self._error_run(settings, year, seed) for year in self._years for seed in CONFIRMATION_SEEDS]
            except FloatingPointError:
                logger.info("%s: trial %d is dropped, a forecast is not finite", self.model_name, number)
                continue
            for run in runs:
                self._record("confirmation", number, settings, run)
            candidates.append(combine_runs(number, settings, runs))
            logger.info("%s: trial %d scored %.4f over all seeds", self.model_name, number, candidates[-1].score)
        winner = choose_candidate(candidates, self.model_class.complexity)
        return winner.settings, winner.runs
