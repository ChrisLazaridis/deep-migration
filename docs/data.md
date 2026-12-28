# Data

## Rules

- **Flow:** the number of citizens of the origin who moved to the destination in one year.
- **Corridor:** one origin and one destination, in that order.
- **No look-ahead:** to forecast year Y, a model sees flows and covariates up to year Y-1 only. It is trained on
  all years up to Y-1. A model that uses the last 5 years of flows starts 5 years after the first training year.
- **Split:** training, validation and evaluation are periods of years. Tuning uses the validation years, the
  comparison uses the evaluation years.
- **Active corridors:** a corridor counts once a flow above zero was reported in an earlier year.
- **Training rows:** active corridors whose flow was reported in that year. `gravity_model` and `minakawa_mlp_rich`
  also need a reported flow in the year before.
- **Scored rows:** active corridors whose flow was reported in that year and in the year before. In the evaluation
  years the corridor must have been active before the first of them, and seven destinations are left out: Colombia,
  Costa Rica, Estonia, Israel, Latvia, Lithuania and Slovenia.
- **Unreported flows:** a model sees them as 0 in the flows of the past.
- **Rows that are not used:** totals and regions in the CSV, and people who move within their own country.

The rules are in [masks.py](../deep_migration/data/masks.py) and
[dataset.py](../deep_migration/data/dataset.py).

## What each model is fed

All inputs are from the year before the forecast.

| Model | Inputs |
|---|---|
| `persistence` | Flow of the last year |
| `rolling_mean_3`, `rolling_mean_5`, `rolling_median_5`, `linear_drift_5`, `exponentially_weighted_mean_5` | Flows of the last 3 or 5 years |
| `destination_scaled_persistence` | Flows of the last 2 years |
| `random_forest`, `surge_classifier` | Flow of the last year |
| `gravity_model` | Flow of the last year, migrant stock, distance, border, official language; population, GDP per capita and unemployment of both countries; the year |
| `minakawa_ggae_gravity`, `minakawa_mlp_paper` | GDP (GDP per capita × population) of all countries, distance, and the graph of last year's flows |
| `minakawa_mlp_rich` | As above, plus population, GDP per capita, inflation, unemployment, foreign investment, trade, urban share, women in the labour force, under-5 mortality, life expectancy, conflict, religion, border, official language, colonial tie, visa, migrant stock and flow of the last year |

Flows, population, GDP, distance and migrant stock enter as logarithms, and so does unemployment in `gravity_model`.
`minakawa_mlp_rich` also takes logarithms of foreign investment, trade, under-5 mortality and conflict deaths, and
standardises its inputs on the training rows.

## Covariates

The tables are in `deep_migration/data/gravity/tables/`. A model asks for a
covariate by the name below. The tables cover 1990 to 2024, so a dataset can have years from 1990 to 2025.

| Country covariate | Unit | Source |
|---|---|---|
| `population`, `population_growth`, `population_density` | persons, %, per km² | World Bank, Penn World Table |
| `gdp`, `gdp_per_capita`, `gni`, `adjusted_income` | US$ | World Bank, Penn World Table |
| `gdp_growth`, `inflation`, `price_level` | %, %, ratio | World Bank |
| `trade_share`, `remittances_share` | % of GDP | World Bank, Penn World Table |
| `foreign_investment` | US$ | World Bank |
| `unemployment`, `labour_force`, `women_in_labour_force` | %, persons, % | World Bank |
| `urban_share`, `secondary_enrolment` | % | World Bank |
| `life_expectancy`, `under5_mortality` | years, per 1,000 births | World Bank |
| `health_spending`, `hospital_beds`, `tuberculosis` | % of GDP, per 1,000, per 100,000 | World Bank |
| `conflict_deaths` | deaths in the year | UCDP Organized Violence |
| `share_christian`, `share_jewish`, `share_muslim`, `share_hindu`, `share_buddhist`, `share_not_religious` | share of the population | World Religion Project |

| Corridor covariate | Unit | Source |
|---|---|---|
| `distance_km` | km between capitals | World Bank coordinates |
| `shares_border` | 0 or 1 | REST Countries |
| `common_official_language`, `common_spoken_language`, `colonial_tie` | 0 or 1 | CEPII GeoDist |
| `visa_needed` | 0 or 1, by year | DEMIG VISA, Passport Index from 2017 |
| `migrant_stock` | persons born in the origin who live in the destination, by year | OECD |

A missing country value becomes the median of all countries in the dataset in that year.
