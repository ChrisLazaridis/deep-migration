"""Fits the final models, one for every evaluation year and seed."""

import json

from deep_migration import registry
from deep_migration.models import base

SEEDS = (101, 202, 303, 404, 505)


def create_model(name, dataset_name, device):
    """Create a model that has not been fitted yet.

    Tunable models get the settings that `tune` saved. Other models use their defaults.

    Args:
        name: Name of the model.
        dataset_name: Name of the dataset it was tuned on.
        device: Where to compute, such as "cpu" or "cuda:0".

    Returns:
        The model, with its device set.

    Raises:
        ValueError: If there is no such model.
        FileNotFoundError: If the model is tunable and has not been tuned on the dataset.
    """
    model_class = registry.get_model(name)
    settings = {}
    if issubclass(model_class, base.Tunable):
        path = registry.run_folder(dataset_name, name) / "settings.json"
        if not path.exists():
            raise FileNotFoundError(f"'{name}' has no settings for '{dataset_name}' yet. Run tune first.")
        settings = json.loads(path.read_text())
    model = model_class(**settings)
    model.device = device
    return model


def fitted_model_path(dataset_name, model_name, year, seed):
    """Return the file of the model that forecasts one year with one seed."""
    return registry.run_folder(dataset_name, model_name) / f"{year}_seed{seed}.joblib"


def seeds_of(model_class):
    """Return the seeds a model is trained with. One is enough if the seed changes nothing."""
    return SEEDS if model_class.uses_seed else SEEDS[:1]


def train(dataset, model_name, device):
    """Fit a model for every evaluation year and seed, and save the fitted models.

    The model for year Y learns from all years up to Y-1.

    Args:
        dataset: The `Dataset`.
        model_name: Name of the model.
        device: Where to compute, such as "cpu" or "cuda:0".
    """
    registry.run_folder(dataset.name, model_name).mkdir(parents=True, exist_ok=True)
    for year in dataset.split.evaluation_years:
        rows = dataset.training_rows(registry.get_model(model_name), year)
        for seed in seeds_of(registry.get_model(model_name)):
            model = create_model(model_name, dataset.name, device)
            model.fit(rows, seed)
            model.save(fitted_model_path(dataset.name, model_name, year, seed))
