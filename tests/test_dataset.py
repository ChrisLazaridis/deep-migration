"""Checks that a CSV becomes a dataset with the right rows."""

import numpy as np
import polars as pl
import pytest

from deep_migration.data import builder
from deep_migration.data import dataset
from deep_migration.data import features
from deep_migration.data import former_states
from deep_migration.data.gravity import store
from deep_migration.models import base
from deep_migration.models import rich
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

    # A model with five past flows learns from the sixth year on, or from the first training year if earlier flows exist.
    later = builder.build_dataset(flows_csv, "later", dataset.YearSplit((2001, 2005), (2006, 2007), (2008, 2010)))
    assert data.training_rows(rules.RollingMean, 2008)["year"].min() == 2000
    first = later.training_rows(rules.RollingMean, 2008).filter(year=2001)
    assert corridor(first, "IND", "DEU")["previous_flow_5"].item() == flows.filter(year=1996)["flow"].item()
    assert later.training_rows(WithCovariates, 2008)["year"].min() == 2001

    # Inputs are scaled over all corridors in the training years. The graph models see all of them.
    WithCovariates.include_unreported = True
    inputs = data.training_rows(WithCovariates, 2008).select("scaled_previous_flow_1", "distance_km").to_numpy()
    assert inputs.mean(axis=0) == pytest.approx([0, 0])
    assert inputs.std(axis=0) == pytest.approx([1, 1])


def test_late_covariates(flows_csv):
    """Learn from years in which some covariates do not exist yet: investment starts in 1970, visas in 1973."""
    earlier = builder.read_table(flows_csv).with_columns(pl.col("year") - 30).rename({"flow": "inflow"})
    earlier.write_csv("earlier.csv")
    split = dataset.YearSplit((1965, 1975), (1976, 1977), (1978, 1980))
    data = builder.build_dataset("earlier.csv", "earlier", split)
    train = data.training_rows(rich.RidgeRich, 1978)
    assert train["year"].min() == 1970

    # A covariate is 0 until it starts, and scaled over the years in which it is known.
    for name, start in (("visa_needed", 1973), ("origin_foreign_investment", 1970)):
        known = train[f"{name.removeprefix('origin_')}_known"]
        assert known.to_list() == (train["year"] > start).cast(pl.Float64).to_list()
        assert (train.filter(known == 0)[name] == 0).all()
        assert train.filter(known == 1)[name].n_unique() > 1
    assert base.known_columns(train) == ["foreign_investment_known", "visa_needed_known"]

    # Visas are known for the first time in the year to forecast. The model never saw them, so they stay 0.
    short = dataset.YearSplit((1965, 1971), (1972, 1973), (1974, 1975))
    short = builder.build_dataset("earlier.csv", "short", short)
    assert (short.forecast_rows(rich.RidgeRich, 1974).select("visa_needed", "visa_needed_known") == 0).to_numpy().all()

    model = rich.RidgeRich()
    model.fit(train, seed=0)
    assert np.isfinite(model.predict(data.forecast_rows(rich.RidgeRich, 1978))).all()


class OneRulePerKind(rules.Persistence):
    """A model with one covariate for each way of summing up a period."""

    country_features = ("population", "unemployment", "inflation")
    scaled_inputs = False


def test_periods(flows_csv):
    """Build a dataset with periods of different length from yearly rows, and from one row per period."""
    split = dataset.YearSplit((1995, 2005), (2006, 2007), (2008, 2010), (1995, 1998, 2000, 2006, 2008))
    data = builder.build_dataset(flows_csv, "periods", split)
    assert data.split.evaluation_years == (2008,)

    # A flow is the average over the years of its period.
    yearly = builder.read_table(flows_csv)
    average = corridor(yearly, "IND", "DEU").filter(pl.col("year").is_between(2000, 2005))["flow"].mean()
    assert corridor(data.flows, "IND", "DEU").filter(year=2000)["flow"].item() == pytest.approx(average)

    # The same flows come from one row per period with everyone who moved in it. Its years show the periods.
    starts, lengths = [1995, 1998, 2000, 2006, 2008], [3, 2, 6, 2, 3]
    start = pl.col("year").replace_strict(range(1995, 2011), np.repeat(starts, lengths))  # [years]
    length = pl.col("year").replace_strict(starts, lengths)
    totals = yearly.group_by("origin", "destination", start).agg(pl.col("flow").mean())
    totals = totals.with_columns(inflow=pl.col("flow") * length).drop("flow")
    totals.write_csv("totals.csv")
    no_periods = dataset.YearSplit((1995, 2005), (2006, 2007), (2008, 2010))
    from_totals = builder.build_dataset("totals.csv", "totals", no_periods)
    assert from_totals.split == split
    assert from_totals.flows["flow"].to_numpy() == pytest.approx(data.flows["flow"].to_numpy(), nan_ok=True)

    # A row describes the period before it: here the years 2000 to 2005.
    row = corridor(data.forecast_rows(OneRulePerKind, 2006), "IND", "DEU").row(0, named=True)
    known = store.country_features(list(OneRulePerKind.country_features))
    known = known.filter(pl.col("country") == "IND", pl.col("year").is_between(2000, 2005)).sort("year")
    assert row["origin_population"] == known["population"][-1]
    assert row["origin_unemployment"] == pytest.approx(known["unemployment"].mean())
    growth = np.prod(1 + known["inflation"].to_numpy() / 100)  # scalar, over [6]
    assert row["origin_inflation"] == pytest.approx((growth ** (1 / 6) - 1) * 100)
    assert row["previous_flow_1"] == corridor(data.flows, "IND", "DEU").filter(year=2000)["flow"].item()

    # Every country covariate has a rule.
    assert set(features.PERIOD_RULES) == set(pl.read_parquet(store.TABLES / "country_year.parquet")["feature"])


def test_beyer_file(tmp_path):
    """Read the file of Beyer et al., which has one row per sex."""
    path = tmp_path / "beyer.csv"
    rows = "ALB,DEU,female,2000,1.5\nALB,DEU,male,2000,1.5\nALB,DEU,female,2001,2\nALB,DEU,male,2001,3\n"
    path.write_text("Origin,Destination,Sex,Year,Flow_estimate\n" + rows)
    assert sorted(builder.read_table(path).rows()) == [("ALB", "DEU", 2000, 3.0), ("ALB", "DEU", 2001, 5.0)]

    # For periods a year runs from its middle to the middle of the next one, so the last year has no flow.
    assert builder.read_table(path, mid_year=True).rows() == [("ALB", "DEU", 2000, 4.0)]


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
