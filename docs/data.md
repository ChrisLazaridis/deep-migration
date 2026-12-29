# Data

## Rules

- **Flow:** the number of citizens of the origin who moved to the destination in one year.
- **Corridor:** one origin and one destination, in that order.
- **No look-ahead:** to forecast year Y, a model sees flows and covariates up to year Y-1 only. It is trained on
  all years up to Y-1. A model that uses the last 5 years of flows starts 5 years after the first training year.
- **Split:** training, validation and evaluation are periods of years. Tuning uses the validation years, the
  comparison uses the evaluation years.
- **Active corridors (the mask):** corridors with at least one reported flow above zero in the training years. Only
  these are used, in tuning, training and evaluation alike. The mask is saved with the dataset and never looks at
  validation or evaluation years. A corridor that starts later is not forecast.
- **Training and scored rows:** active corridors whose flow was reported in that year and in the year before. The
  graph models also see the other active corridors, as part of the graph, but do not learn from their flows.
- **Unreported flows** are missing, not zero. Where a model needs a past flow that was not reported, it gets the
  last reported one, or 0 if there was none.
- **Forecasts below 0** count as 0 migrants, for every model, in tuning and in the comparison.
- **Former states:** some destinations report migrants from Yugoslavia, Serbia and Montenegro, the Soviet Union or
  Czechoslovakia. In the training years, such a number is split over the present countries in
  [former_states.py](../deep_migration/data/former_states.py). This is a choice per dataset: with
  `--no-split-former-states`, `build-dataset` leaves these migrants out. The rules of the split:
  - Each country gets its usual share. This compares how many migrants the destination reports for each of them, on
    average over the three training years nearest in time that have a number above zero for that country. These can be
    later years. A country that the destination never reports gets nothing.
  - The share of a country that the destination does report in that year is left out, because the number may contain it.
    So reported numbers never change. A 0 next to the number of a former state counts as not reported.
  - All shares together are at most what the destination's total of all origins leaves open, so that nobody counts twice.
  - From here on, a split flow counts as a reported one. After the training years nothing is split, so models are tuned
    and scored on numbers that the destinations reported themselves.
  - All estimates are saved with the dataset in `former_states.parquet`: the former state, the country, the destination,
    the year, the usual share and the estimated flow. A dataset without that file has no estimates.
- **Rows that are not used:** other codes in the CSV that are not present countries, and people who move within their
  own country. In the OECD file these codes are totals, regions and stateless people. `build-dataset` prints them.
- **Scaling:** a model gets its inputs already scaled, by one rule, unless it asks for them in their own units.
  Skewed inputs are first taken as logarithms.
  Then every input gets mean 0 and standard deviation 1. Both are measured over all active corridors in the years the
  model trains on, so each evaluation year has its own scales: a model for 2021 uses the years up to 2020. A country
  covariate has one scale for origins and destinations. The past flows also stay available in migrants.

The rules are in [masks.py](../deep_migration/data/masks.py), [dataset.py](../deep_migration/data/dataset.py) and
[scaling.py](../deep_migration/data/scaling.py).

## What each model is fed

All inputs are from the year before the forecast.

| Model | Inputs |
|---|---|
| `persistence` | Flow of the last year |
| `rolling_mean`, `rolling_median`, `linear_drift` | Flows of the last 5 years, or of fewer if tuning chooses so |
| `exponentially_weighted_mean` | Flows of the last 5 years |
| `destination_scaled_persistence` | Flow of the last year, and the growth of all flows into the destination over the last 2 years |
| `random_forest`, `surge_classifier` | Flow of the last year |
| `gravity_model` | Flow of the last year, migrant stock, distance, border, official language; population, GDP per capita and unemployment of both countries. Each training year has its own level, and forecasts use the average level |
| `radiation_model`, `radiation_model_directional` | Population of all countries, distance, and the flows of the last year, added up per origin over its active corridors. That sum is spread over the destinations. Nothing is learned and nothing is scaled |
| `poisson_gravity` | The same as `gravity_model`, but it learns the number of migrants itself, not its logarithm |
| `minakawa_ggae_gravity`, `minakawa_mlp_paper` | GDP of all countries, distance, and the graph of last year's flows. GDP and distance are not scaled: as in the paper, the models take their logarithms |
| `minakawa_ggae_gravity_scaled`, `minakawa_mlp_paper_scaled` | The same two models, with GDP and distance scaled |
| `minakawa_mlp_rich` | GDP, distance and the graph as above, but scaled, plus population, GDP per capita, inflation, unemployment, foreign investment, trade, urban share, women in the labour force, under-5 mortality, life expectancy, conflict, religion, climate (six covariates), people who live closer, border, official language, colonial tie, visa, migrant stock and flow of the last year |
| `boosted_trees`, `random_forest_rich`, `ridge_rich` | All covariates of `minakawa_mlp_rich`, and the flows of the last 5 years. They learn the change of log(1 + flow) from the last year |

The first four rows and the radiation models use past flows in migrants. All other models except the two with raw GDP
and distance use the scaled inputs. These are taken as logarithms first: flows, migrant stock, distance, population and
its density, labour force, GDP and its growth, GDP per capita, inflation, unemployment, foreign investment, trade,
remittances, under-5 mortality, conflict deaths, precipitation and people who live closer. Models that learn a flow
learn log(1 + flow), except where the table says otherwise.

## Covariates

The tables are in `deep_migration/data/gravity/tables/`, with the source of every value next to it. A model asks
for a covariate by the name below. A dataset can have years from 1961 to 2026.

| Country covariate | Unit | Years | Source, then fallback |
|---|---|---|---|
| `population` | persons | 1960–2025 | World Bank, then UN World Population Prospects |
| `population_growth`, `population_density` | %, per km² | 1960–2025 | World Bank, then UN World Population Prospects |
| `life_expectancy`, `under5_mortality` | years, per 1,000 births | 1960–2025 | World Bank, then UN World Population Prospects |
| `gdp`, `gdp_per_capita` | constant 2015 US$ | 1960–2025 | World Bank, then Penn World Table |
| `gdp_growth`, `inflation` | % | 1961/1960–2025 | World Bank |
| `trade_share`, `foreign_investment`, `remittances_share` | % of GDP | 1960/1970–2025 | World Bank |
| `unemployment`, `labour_force`, `women_in_labour_force` | %, persons, % | 1990/1991–2025 | World Bank |
| `urban_share`, `secondary_enrolment` | % | 1960/1970–2025 | World Bank |
| `conflict_deaths` | deaths in the year | 1989–2025 | UCDP Organized Violence |
| `armed_conflict`, `war` | 1 from 25 and from 1,000 deaths in the year on, else 0 | 1989–2025 | UCDP Organized Violence |
| `share_christian`, `share_jewish`, `share_muslim`, `share_hindu`, `share_buddhist`, `share_not_religious` | share of these six groups together | every 5 years, 1960–2010 | World Religion Project |
| `temperature`, `precipitation` | °C on average, mm in the year | 1960–2025 | CRU CY 4.10, then the World Bank climate portal, which ends in 2022 |
| `rainy_days` | days in the year with at least 0.1 mm | 1960–2025 | CRU CY 4.10 |
| `temperature_anomaly`, `precipitation_anomaly`, `rainy_days_anomaly` | standard deviations | 1960–2025 | Computed from the three rows above |

- **Climate** values are averages over the area of a country, not over its people. An anomaly says how unusual a year
  was: the value minus the mean of the 30 years before, divided by their standard deviation. The portal fills in 18
  countries and territories, among them Taiwan and Palestine. Neither source has their rainy days, so they get the median,
  like every gap. Their other values, also the anomalies, stay at those of 2022 in later years. Where weather stations
  are missing, CRU uses the average of 1961–1990. Where that makes all 30 years equal, such as for rain in the Falkland
  Islands, there is no anomaly.
- **Fallbacks** for the economy and the population are scaled to the World Bank level in the nearest year that both
  have, so that a change of source does not change the level. Growth rates are not scaled.
- **Gaps** take the last known earlier value. If a country has none, it gets that year's median over all countries
  with a value. A later value is never used. A model that needs a covariate from before its first year stops with a
  message.
- **Revised figures:** these are the figures published in December 2026, not the ones known in the year itself. The climate
  figures of a year come out in the middle of the next one.
- **Former states:** in the religion, conflict and visa data, Serbia continues Yugoslavia and Russia the Soviet Union.
  The World Bank and the UN give each present country its own series, also for the years before it was founded.

| Corridor covariate | Unit | Source |
|---|---|---|
| `distance_km` | km between capitals | CEPII Gravity 2022; World Bank coordinates for Kosovo, the Isle of Man and the US Virgin Islands |
| `shares_border` | 0 or 1 | CEPII Gravity 2022, without six pairs that do not touch on land; Kosovo by hand |
| `common_official_language`, `common_spoken_language` | 0 or 1 | CEPII Gravity 2022; 13 small countries and territories use a related country, such as France for Monaco |
| `colonial_tie` | 0 or 1, one ever ruled the other | CEPII GeoDist, then CEPII Gravity 2022 |
| `visa_needed` | 0 or 1, by year | DEMIG VISA for 1990–2013, Passport Index for 2017–2026. 2014–2016 take the value of 2013 |
| `migrant_stock` | persons born in the origin who live in the destination, by year | OECD; UN International Migrant Stock 2024 for the years before a destination reports to the OECD |
| `people_closer` | persons who live closer to the origin than the destination does, by year | Computed from `population` and `distance_km` of all countries |
| `people_closer_same_direction` | the same, but people count less the further they are from the direction of the destination | Computed likewise |

**Visa:** needed means a visa, an e-visa or an electronic authorisation before the trip, or no admission at all. Not
needed means visa-free or a visa on arrival. Entry bans during the pandemic count as no admission, which raises the
share in 2021. In 2017 the source does not show electronic authorisations, so those count as visa-free that year.

**Migrant stock:** Japan, South Korea, Colombia and Costa Rica do not report to the OECD, so they always use the UN. It
has a number every five years, and each is used from its own year on. For some countries, such as Japan, the UN counts
foreign citizens instead of people born abroad.

The hand-made choices are listed at the top of [pairs.py](../deep_migration/data/gravity/pairs.py) and
[visa.py](../deep_migration/data/gravity/visa.py). Twelve small territories have no known distance.

**People closer:** this is the number that the radiation model of Simini et al. (2012) uses. Neither the people of the
origin nor those of the destination are in it, nor countries exactly as far away. In the version with a direction,
people count with (1 + cos(angle)) / 2, where the angle is the one between their capital and that of the destination, as
seen from the origin (Kluge et al. 2022). An unknown distance counts as the median distance.

**Gaps:** like country covariates, yearly ones take the last known earlier value, then the median of that year. A
migrant stock that was never reported is 0. A corridor without a known distance gets the median over all corridors for
every fixed covariate.

## Credits and licences

The tables in this repository are derived from the sources below: recoded, joined, and filled as described above. They
stay under the terms of their sources, not under the licence of the code.

| Source | Please cite | Terms |
|---|---|---|
| [World Bank](https://datatopics.worldbank.org/world-development-indicators/) | World Bank (2026), World Development Indicators | CC BY 4.0 |
| [UN Population Division](https://population.un.org/wpp/) | United Nations (2024), World Population Prospects 2024 | CC BY 3.0 IGO |
| [UN Population Division](https://www.un.org/development/desa/pd/content/international-migrant-stock) | United Nations (2024), International Migrant Stock 2024 | CC BY 3.0 IGO |
| [OECD](https://data-explorer.oecd.org/) | OECD, International Migration Database | [OECD terms](https://www.oecd.org/en/about/terms-conditions.html), by default CC BY 4.0 |
| [Penn World Table 11.0](https://www.rug.nl/ggdc/productivity/pwt/) | Feenstra, Inklaar and Timmer (2015), The Next Generation of the Penn World Table, American Economic Review 105(10) | CC BY 4.0 |
| [UCDP](https://ucdp.uu.se/downloads/) | Uppsala Conflict Data Program, Organized Violence dataset 26.1 | CC BY 4.0 |
| [CRU CY 4.10](https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/crucy.2606161920.v4.10/) | Climatic Research Unit, University of East Anglia; Harris, Osborn, Jones and Lister (2020), Version 4 of the CRU TS monthly high-resolution gridded multivariate climate dataset, Scientific Data 7, 109 | ODbL 1.0, the contents DbCL 1.0: credit the source and share derived tables under the same licence. This covers all climate values here, also the anomalies |
| [World Bank climate portal](https://climateknowledgeportal.worldbank.org/) | World Bank, Climate Change Knowledge Portal, observed data from CRU TS 4.07 | CC BY 4.0 |
| [CEPII Gravity](https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=8), version 202211 | Conte, Cotterlaz and Mayer (2022), The CEPII Gravity Database, CEPII Working Paper 2022-05 | Etalab 2.0 |
| [CEPII GeoDist](https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=6) | Mayer and Zignago (2011), Notes on CEPII's distances measures, CEPII Working Paper 2011-25 | Etalab 2.0 |
| [World Religion Project](https://correlatesofwar.org/data-sets/world-religion-data/) | Maoz and Henderson (2013), The World Religion Dataset, 1945–2010, International Interactions 39 | None stated |
| [DEMIG VISA](https://www.migrationinstitute.net/demig-data) | DEMIG (2015), DEMIG VISA, version 1.4, Full Edition, International Migration Institute, University of Oxford | © DEMIG June 2015, all rights reserved |
| Passport Index, [2017–2025](https://github.com/ilyankou/passport-index-dataset) and [2026](https://github.com/imorte/passport-index-data) | passportindex.org, collected by Ilya Ilyankou and imorte | MIT for 2017–2025; the 2026 collection grants no rights to the data |

## Rebuild the tables

`python -m deep_migration.data.gravity.build` rebuilds them from the raw files in `Data/gravity/`. It downloads most
files itself. The others have to be put there by hand, and
[sources.py](../deep_migration/data/gravity/sources.py) says where to find them. Install the extra packages with
`uv sync --extra cpu --group gravity`.
