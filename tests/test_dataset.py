"""Checks that a CSV becomes a dataset with the right rows."""

import polars as pl
import pytest

from deep_migration.data import builder
from deep_migration.data import dataset
from deep_migration.models import rules


def corridor(rows, origin, destination):
    """Return the rows of one corridor."""
    return rows.filter(pl.col("origin") == origin, pl.col("destination") == destination)


class WithCovariates(rules.Persistence):
    """A model that asks for one covariate of each kind."""

    pair_features = ("distance_km",)
    country_features = ("population",)


def test_dataset(flows_csv):
    """Build, save and load a dataset, then look at what a model gets to see."""
    split = dataset.YearSplit((1995, 2005), (2006, 2007), (2008, 2010))
    builder.build_dataset(flows_csv, "toy", split)
    data = dataset.Dataset.load("toy")
    assert data.split == split
    assert "W" not in data.countries

    # The training rows end before the forecast year. They need a flow in that year and the one before.
    train = data.training_rows(WithCovariates, 2008)
    assert train["year"].max() == 2007
    assert not {2004, 2005} & set(corridor(train, "ALB", "CAN")["year"])

    # In place of the blank flow of 2004, a model sees the one of 2003.
    albania = data.forecast_rows(WithCovariates, 2005)
    assert corridor(albania, "ALB", "CAN")["previous_flow_1"].item() == (
        corridor(data.flows, "ALB", "CAN").filter(year=2003)["flow"].item()
    )

    # Afghanistan to Canada had no flow above zero in the training years.
    assert corridor(data.forecast_rows(WithCovariates, 2010), "AFG", "CAN").is_empty()

    # The past flow is that of the year before.
    row = corridor(data.forecast_rows(WithCovariates, 2008), "IND", "DEU").row(0, named=True)
    flows = corridor(data.flows, "IND", "DEU")
    assert row["previous_flow_1"] == flows.filter(year=2007)["flow"].item()

    # Inputs are scaled over all corridors in the training years. The graph models see all of them.
    WithCovariates.include_unreported = True
    inputs = data.training_rows(WithCovariates, 2008).select("scaled_previous_flow_1", "distance_km").to_numpy()
    assert inputs.mean(axis=0) == pytest.approx([0, 0])
    assert inputs.std(axis=0) == pytest.approx([1, 1])
