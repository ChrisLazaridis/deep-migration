"""Puts the inputs of all models that ask for scaled inputs on one scale.

Skewed inputs are taken as logarithms. Then every input gets mean 0 and standard deviation 1 over all
active corridors in the years a model trains on. A model for a later year trains on more years, so it
gets new scales. The forecast year itself is never measured.

A covariate that is empty because it starts later becomes 0, which is its mean. Its column
`<name>_known` is not scaled.
"""

import polars as pl

# Inputs with a few very large values, which would otherwise set the scale for all others. Some can be
# negative, so the logarithm is sign(x) * log(1 + |x|).
LOGARITHMIC = (
    "previous_flow",
    "migrant_stock",
    "distance_km",
    "population",
    "population_density",
    "labour_force",
    "gdp",
    "gdp_per_capita",
    "gdp_growth",
    "inflation",
    "unemployment",
    "foreign_investment",
    "trade_share",
    "remittances_share",
    "under5_mortality",
    "conflict_deaths",
    "precipitation",
    "people_closer",
    "people_closer_same_direction",
)


def scale_inputs(rows, model, forecast_year):
    """Scale all inputs of a model.

    Args:
        rows: Table with the past flows and covariates of the model, for its training years and the
            forecast year.
        model: A model or model class. Its attributes say which inputs it uses.
        forecast_year: The year to forecast. Only the rows of earlier years are measured.

    Returns:
        The rows with scaled covariates. The past flows stay in migrants, and their scaled versions
        are added as `scaled_previous_flow_1` and so on.
    """
    past_flows = [f"previous_flow_{lag}" for lag in range(1, model.history_years + 1)]
    rows = rows.with_columns(pl.col(past_flows).name.prefix("scaled_"))
    scaled_flows = [f"scaled_{column}" for column in past_flows]
    # All past flows share the scale of last year's flow.
    rows = _scale(rows, "previous_flow", scaled_flows, scaled_flows[:1], forecast_year)
    for name in model.pair_features:
        rows = _scale(rows, name, [name], [name], forecast_year)
    for name in model.country_features:
        sides = [f"origin_{name}", f"destination_{name}"]
        rows = _scale(rows, name, sides, sides, forecast_year)
    return rows


def _scale(rows, name, columns, measured_columns, forecast_year):
    """Scale the columns of one input with a shared mean and standard deviation.

    Args:
        rows: The table.
        name: Name of the input, to look up whether it is taken as a logarithm.
        columns: The columns to scale.
        measured_columns: The columns that the mean and the standard deviation are taken from.
        forecast_year: Only rows of earlier years are measured.

    Returns:
        The table with the scaled columns. An input that never changes becomes 0. So does one that has
        no value yet in the measured rows, together with its column `<name>_known`.
    """
    values = pl.col(columns).cast(pl.Float64)
    if name in LOGARITHMIC:
        values = values.sign() * values.abs().log1p()
    rows = rows.with_columns(values)
    measured = rows.filter(pl.col("year") < forecast_year).select(measured_columns).drop_nulls()
    if measured.is_empty():
        # The model cannot learn from it, not even if it is known in the forecast year.
        return rows.with_columns(pl.lit(0.0).alias(column) for column in [*columns, f"{name}_known"])
    measured = measured.to_numpy()  # [rows, columns]
    deviation = measured.std() if measured.min() < measured.max() else 1
    return rows.with_columns(((pl.col(columns) - measured.mean()) / deviation).fill_null(0))
