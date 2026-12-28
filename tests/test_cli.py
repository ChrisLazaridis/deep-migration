"""Runs the four commands one after the other."""

import polars as pl
from typer import testing

from deep_migration import cli


def run(*arguments):
    """Run one command and stop the test if it fails."""
    result = testing.CliRunner().invoke(cli.app, arguments, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output


def test_commands(flows_csv, tmp_path):
    """Go from a CSV to a report."""
    years = ["--train", "1995-2005", "--validation", "2006-2007", "--evaluation", "2008-2010"]
    run("build-dataset", str(flows_csv), "--name", "toy", *years)
    for model in ("gravity_model", "surge_classifier"):
        run("tune", "--dataset", "toy", "--model", model)
    for model in ("persistence", "gravity_model", "surge_classifier"):
        run("train", "--dataset", "toy", "--model", model)
    output = run("compare", "--dataset", "toy", "--model", "gravity_model")

    assert "random_forest" in output  # listed as not trained
    metrics = pl.read_parquet(tmp_path / "reports" / "toy" / "metrics.parquet")
    assert set(metrics["model"]) == {"persistence", "gravity_model", "surge_classifier"}
    assert list((tmp_path / "reports" / "toy").glob("*.png"))
