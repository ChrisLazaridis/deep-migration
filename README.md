# Deep Migration

A small framework for yearly forecasts of migration between countries. You give it a CSV of flows. It turns
the CSV into a dataset, tunes a set of forecasting models on it, and compares them with any model you write.

The covariates (population, income, distance, visas, conflict, climate and so on) are part of the package, so there is
nothing to download. See [docs/data.md](docs/data.md) for their sources and for what each model is fed.

## Install

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra cpu     # laptop
uv sync --extra cuda    # server with an NVIDIA GPU
```

## Use

**1. Make a dataset.** The CSV has the columns `origin`, `destination` (ISO3 codes), `year` and `inflow`, or it
is an export of the OECD migration database or the file of [Beyer et al.](docs/data.md#flow-data) A dataset is one CSV
with one split by years.

```bash
uv run deep-migration build-dataset flows.csv --name oecd \
    --train 1995-2015 --validation 2016-2018 --evaluation 2019-2023
```

Migrants filed under a former state, such as Yugoslavia, are split over the present countries. Add
`--no-split-former-states` to leave them out instead. See the rules in [docs/data.md](docs/data.md).

A flow can also cover several years. If the years in the CSV are more than one year apart, each is read as the first
year of a period, and its inflow as everyone who moved until the next one. Yearly flows are averaged over periods if
you list their first years. The periods may differ in length:

```bash
uv run deep-migration build-dataset annual_flow_estimates_v1.0.csv --name beyer_periods \
    --train 1960-2014 --validation 2015-2019 --evaluation 2020-2023 \
    --period-starts 1960,1970,1980,1990,1995,2000,2005,2010,2015,2020
```

With such a dataset, read "period" for "year" in the steps below. Flows and forecasts are then migrants per year.

**2. Tune the models.** This finds the settings of the models that have any, on the validation years. Leave out `--model`
to tune all of them.
If the search is interrupted, run the command again and it continues. To start over, delete the model's folder in
`runs/`. Do that too if you build a different dataset under an old name.

```bash
uv run deep-migration tune --dataset oecd --model random_forest
```

**3. Train.** Every evaluation year gets its own model, trained on all years before it. Models with a random part
are trained with 5 seeds.

```bash
uv run deep-migration train --dataset oecd
```

**4. Compare.** This scores all trained models on the evaluation years. Differences are taken from the model you
name, or from last year's flow (`persistence`) if you name none.

```bash
uv run deep-migration compare --dataset oecd --model my_model
```

It also scores how well every model forecasts surges and declines. A flow surges when log(1 + flow) rises by more than
0.35 from the year before (about 42% more migrants), and declines when it falls by more than 0.35. A model forecasts a
surge when its own forecast rises that much. Precision, recall and F1 are in `metrics.parquet`: overall, per year and per
destination.

**5. See which inputs matter.** This explains the forecasts of the trained `boosted_trees` with SHAP values: how much each
input moves a forecast up or down, in log(1 + flow).

```bash
uv run deep-migration explain --dataset oecd
```

This shows what the model uses, not what causes migration: inputs that move together share the credit, and the trees can
use a covariate just to recognise a country.

The GPU is used if there is one. Choose a card with `--device cuda:0`, or the CPU with `--device cpu`.

| Folder | Content |
|---|---|
| `datasets/<name>/` | Flows, active corridors and the year split |
| `runs/<name>/<model>/` | Chosen settings, all tuning trials and the fitted models |
| `reports/<name>/` | Tables (parquet) and plots |

## Add your own model

Put a file in `deep_migration/models/`. It is found automatically.

```python
from deep_migration import registry
from deep_migration.models import base


@registry.register_model("my_model")
class MyModel(base.MigrationModel):
    """Forecasts the mean of the last three years."""

    history_years = 3
    pair_features = ("distance_km",)
    country_features = ("population",)

    def fit(self, train, seed):
        """Nothing to learn."""

    def predict(self, rows):
        """Return one forecast per row."""
        past_flows = rows.select("previous_flow_1", "previous_flow_2", "previous_flow_3")
        return past_flows.mean_horizontal().to_numpy()
```

- `train` and `rows` are Polars tables with one row per corridor and year. Their columns are `origin`,
  `destination`, `year`, `previous_flow_1` to `previous_flow_3`, `distance_km`, `origin_population` and
  `destination_population`. `train` also has `flow`, the number to learn.
- The covariates arrive scaled: mean 0 and standard deviation 1 over all active corridors in the years the model
  trains on. The past flows are in migrants, and `scaled_previous_flow_1` to `scaled_previous_flow_3` hold their scaled versions.
  To get the covariates in their own units instead, set `scaled_inputs = False`.
- `predict` returns the expected number of migrants for each row, in the same order.
- Any library works. For a neural network, put it on `self.device`.

[docs/data.md](docs/data.md) lists all covariates. The interface is documented in
[models/base.py](deep_migration/models/base.py).

## Licence

The code is under the [MIT licence](LICENSE). The data tables stay under the terms of their sources, which are listed in
[docs/data.md](docs/data.md#credits-and-licences).

## Tests

```bash
uv run pytest
```
