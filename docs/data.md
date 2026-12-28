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

The tables are in `deep_migration/data/gravity/tables/`, with the source of every value next to it. A model asks
for a covariate by the name below. A dataset can have years from 1961 to 2026.

| Country covariate | Unit | Years | Source, then fallback |
|---|---|---|---|
| `population` | persons | 1960–2025 | World Bank, then UN World Population Prospects |
| `population_growth`, `population_density` | %, per km² | 1960–2025 | World Bank, then UN World Population Prospects |
| `life_expectancy`, `under5_mortality` | years, per 1,000 births | 1960–2025 | World Bank, then UN World Population Prospects |
| `gdp`, `gdp_per_capita` | constant 2015 US$ | 1960–2025 | World Bank, then Penn World Table |
| `gdp_growth`, `inflation` | % | 1960–2025 | World Bank |
| `trade_share`, `foreign_investment`, `remittances_share` | % of GDP | 1960/1970–2025 | World Bank |
| `unemployment`, `labour_force`, `women_in_labour_force` | %, persons, % | 1990/1991–2025 | World Bank |
| `urban_share`, `secondary_enrolment` | % | 1960/1970–2025 | World Bank |
| `conflict_deaths` | deaths in the year | 1989–2025 | UCDP Organized Violence |
| `share_christian`, `share_jewish`, `share_muslim`, `share_hindu`, `share_buddhist`, `share_not_religious` | share of these six groups together | every 5 years, 1960–2010 | World Religion Project |

- **Fallbacks** are scaled to meet the World Bank series in the nearest year that both have, so a change of source
  makes no jump. Growth rates are not scaled.
- **Gaps** take the last known earlier value. If a country has none, it gets the median of all countries of the
  dataset in that year. A later value is never used.
- **Revised figures:** these are the figures published in December 2026, not the ones known in the year itself.
- **Former states:** Serbia continues Yugoslavia, Russia the Soviet Union, and East and West Germany count as
  Germany. Czechoslovakia is left out.

| Corridor covariate | Unit | Source |
|---|---|---|
| `distance_km` | km between capitals | CEPII Gravity 2022; World Bank coordinates for Kosovo, the Isle of Man and the US Virgin Islands |
| `shares_border` | 0 or 1 | CEPII Gravity 2022, without six pairs that do not touch on land; Kosovo by hand |
| `common_official_language`, `common_spoken_language` | 0 or 1 | CEPII Gravity 2022; 13 small countries and territories use a related country, such as France for Monaco |
| `colonial_tie` | 0 or 1, one ever ruled the other | CEPII GeoDist, then CEPII Gravity 2022 |
| `visa_needed` | 0 or 1, by year | DEMIG VISA for 1990–2013, Passport Index for 2017–2026. 2014–2016 take the value of 2013 |
| `migrant_stock` | persons born in the origin who live in the destination, by year | OECD; UN International Migrant Stock 2024 for the years before a destination reports to the OECD |

**Visa:** needed means a visa, an e-visa or an electronic authorisation before the trip, or no admission at all. Not
needed means visa-free or a visa on arrival. In 2017 the source does not show electronic authorisations, so those
count as visa-free that year.

**Migrant stock:** Japan, South Korea, Colombia and Costa Rica do not report to the OECD, so they always use the UN. It
has a number every five years, and each is used from its own year on. For some countries, such as Japan, the UN counts
foreign citizens instead of people born abroad.

The hand-made choices are listed at the top of [pairs.py](../deep_migration/data/gravity/pairs.py). Twelve small
territories have no known distance. A missing distance, border, language or tie becomes the median over all corridors. A migrant stock that was never
reported is 0, and an unknown visa rule is the most common one of that year.

## Rebuild the tables

`python -m deep_migration.data.gravity.build` rebuilds them from the raw files in `Data/gravity/`. It downloads most
files itself. The others have to be put there by hand, and
[sources.py](../deep_migration/data/gravity/sources.py) says where to find them. Install the extra packages with
`uv sync --extra cpu --group gravity`.
