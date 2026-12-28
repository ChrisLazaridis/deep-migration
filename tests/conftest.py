"""A small made-up set of flows that all tests share."""

import numpy as np
import polars as pl
import pytest

ORIGINS = ["AFG", "ALB", "BRA", "IND", "MAR", "POL", "TUR", "UKR"]
DESTINATIONS = ["CAN", "DEU", "FRA", "GBR", "SWE"]


@pytest.fixture
def flows_csv(tmp_path, monkeypatch):
    """Write an OECD-style CSV into an empty working folder and return its path.

    It holds 8 origins, 5 destinations and the years 1995 to 2010. Three things are special:
    Afghanistan to Canada has no flows before 2009, Albania to Canada is blank in 2004, and there is
    one row with the total of all origins.
    """
    monkeypatch.chdir(tmp_path)
    corridors = pl.DataFrame({"CITIZENSHIP": ORIGINS}).join(pl.DataFrame({"REF_AREA": DESTINATIONS}), how="cross")
    rows = corridors.join(pl.DataFrame({"TIME_PERIOD": range(1995, 2011)}), how="cross")
    generator = np.random.default_rng(7)
    sizes = np.repeat(generator.uniform(2, 8, len(corridors)), 16)
    flows = np.exp(sizes + generator.normal(0, 0.4, len(rows))).round()

    from_afghanistan = (pl.col("CITIZENSHIP") == "AFG") & (pl.col("REF_AREA") == "CAN")
    from_albania = (pl.col("CITIZENSHIP") == "ALB") & (pl.col("REF_AREA") == "CAN")
    rows = rows.with_columns(pl.Series("OBS_VALUE", flows)).with_columns(
        pl.when(from_afghanistan & (pl.col("TIME_PERIOD") < 2009))
        .then(0.0)
        .when(from_albania & (pl.col("TIME_PERIOD") == 2004))
        .then(None)
        .otherwise("OBS_VALUE")
        .alias("OBS_VALUE")
    )
    total = pl.DataFrame({"CITIZENSHIP": "W", "REF_AREA": "CAN", "TIME_PERIOD": 2000, "OBS_VALUE": 1e6})
    path = tmp_path / "flows.csv"
    pl.concat([rows, total], how="vertical_relaxed").write_csv(path)
    return path
