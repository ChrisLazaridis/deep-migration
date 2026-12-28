"""Checks that the tuner finds settings that a model accepts."""

import pytest

from deep_migration import registry
from deep_migration.data import builder
from deep_migration.data import dataset
from deep_migration.models import training
from deep_migration.models import tuning


@pytest.fixture
def data(flows_csv):
    """Return a small dataset."""
    return builder.build_dataset(flows_csv, "toy", dataset.YearSplit((1995, 2005), (2006, 2007), (2008, 2010)))


@pytest.mark.parametrize("name", ["random_forest", "surge_classifier", "minakawa_mlp_rich"])
def test_tuning(data, name, monkeypatch):
    """Tune one model of each kind with a very short search, and load it with the result."""
    model_class = registry.get_model(name)
    monkeypatch.setattr(model_class, "trials", 2)
    monkeypatch.setattr(model_class, "n_estimators", 5, raising=False)
    monkeypatch.setattr(model_class, "MAX_EPOCHS", 20, raising=False)

    settings = tuning.Tuner(data, name, "cpu").tune()

    model = training.create_model(name, "toy", "cpu")
    assert all(getattr(model, setting) == value for setting, value in settings.items())


def test_only_baselines_are_tuned(data):
    """Refuse to tune a model without a search space."""
    with pytest.raises(ValueError, match="baseline"):
        tuning.Tuner(data, "persistence", "cpu").tune()
