"""Checks that a CSV becomes a dataset with the right rows."""

import polars as pl
import pytest

from deep_migration.data import builder
from deep_migration.data import dataset
from deep_migration.data import former_states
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


def test_beyer_file(tmp_path):
    """Read the file of Beyer et al., which has one row per sex."""
    path = tmp_path / "beyer.csv"
    path.write_text("Origin,Destination,Sex,Year,Flow_estimate\nALB,DEU,female,2000,1.5\nALB,DEU,male,2000,1.5\n")
    assert builder.read_table(path).rows() == [("ALB", "DEU", 2000, 3.0)]


def test_former_states():
    """Split Czechoslovakia in the proportions of the nearest years, without counting anyone twice."""
    rows = [
        ("CSK_F", "DEU", 2000, 90.0),
        ("CZE", "DEU", 2001, 10.0),
        ("SVK", "DEU", 2001, 20.0),
        # Canada lists 100 people from Czechoslovakia, but 70 of them also as Czechs.
        ("W", "CAN", 2000, 500.0),
        ("POL", "CAN", 2000, 400.0),
        ("CZE", "CAN", 2000, 70.0),
        ("SVK", "CAN", 2000, 0.0),
        ("CSK_F", "CAN", 2000, 100.0),
        ("CZE", "CAN", 2002, 70.0),
        ("SVK", "CAN", 2002, 70.0),
        # After the training years nothing is split.
        ("CSK_F", "DEU", 2006, 90.0),
    ]
    table = pl.DataFrame(rows, schema=["origin", "destination", "year", "flow"], orient="row")
    pieces = former_states.split_former_states(table, ["CAN", "CZE", "DEU", "POL", "SVK"], 1995, 2005)
    assert sorted(pieces.select(table.columns).rows()) == [("CZE", "DEU", 2000, 30.0), ("SVK", "CAN", 2000, 30.0), ("SVK", "DEU", 2000, 60.0)]


def test_former_states_are_optional(flows_csv):
    """Build one dataset with the split of former states and one without them."""
    with flows_csv.open("a") as file:
        file.write("CSK_F,DEU,2000,90\nCZE,DEU,2001,30\n")
    split = dataset.YearSplit((1995, 2005), (2006, 2007), (2008, 2010))
    with_split = builder.build_dataset(flows_csv, "with", split)
    without = builder.build_dataset(flows_csv, "without", split, split_former_states=False)
    assert corridor(with_split.flows, "CZE", "DEU").rows() == [("CZE", "DEU", 2000, 90.0), ("CZE", "DEU", 2001, 30.0)]
    assert corridor(without.flows, "CZE", "DEU").rows() == [("CZE", "DEU", 2001, 30.0)]

    # The estimates are saved with the dataset that has them.
    estimates = pl.read_parquet("datasets/with/former_states.parquet")
    assert estimates.rows() == [("CSK", "CZE", "DEU", 2000, 1.0, 90.0)]
    assert not (flows_csv.parent / "datasets/without/former_states.parquet").exists()
