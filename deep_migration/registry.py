"""Finds models by name and says where datasets, runs and reports are stored."""

import functools
import importlib
import pathlib
import pkgutil

DATASETS = pathlib.Path("datasets")
RUNS = pathlib.Path("runs")
REPORTS = pathlib.Path("reports")

_model_classes = {}


def register_model(name):
    """Return a class decorator that registers a model under a name.

    Example:
        @registry.register_model("my_model")
        class MyModel(MigrationModel): ...

    Args:
        name: The name used on the command line and in the reports.
    """
    return functools.partial(_add_model, name)


def _add_model(name, model_class):
    """Store a model class under its name and return it unchanged."""
    known = _model_classes.get(name)
    if known is not None and known.__qualname__ != model_class.__qualname__:
        raise ValueError(f"Two models are called '{name}'. Give one of them another name.")
    model_class.name = name
    _model_classes[name] = model_class
    return model_class


def models():
    """Import every module in `deep_migration.models` and return all models.

    Returns:
        A dict from model name to model class, in alphabetical order.
    """
    package = importlib.import_module("deep_migration.models")
    for module in pkgutil.iter_modules(package.__path__):
        importlib.import_module(f"deep_migration.models.{module.name}")
    return dict(sorted(_model_classes.items()))


def get_model(name):
    """Return the model class registered under a name, or explain what exists."""
    available = models()
    if name not in available:
        raise ValueError(f"There is no model called '{name}'. Choose from: {', '.join(available)}.")
    return available[name]


def dataset_folder(dataset_name):
    """Return the folder that holds a dataset."""
    return DATASETS / dataset_name


def run_folder(dataset_name, model_name):
    """Return the folder with the settings and fitted models of one model on one dataset."""
    return RUNS / dataset_name / model_name


def report_folder(dataset_name):
    """Return the folder with the tables and plots of one dataset."""
    return REPORTS / dataset_name
