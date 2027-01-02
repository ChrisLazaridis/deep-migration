# Data

## Rules

- **Flow:** the number of people who moved from the origin to the destination in one year, or per year in a
  [period of several years](#periods-of-several-years). What the origin is depends
  on the CSV, see [Flow data](#flow-data).
- **Corridor:** one origin and one destination, in that order.
- **No look-ahead:** to forecast year Y, a model sees flows and covariates up to year Y-1 only. It is trained on
  all years up to Y-1. A model that uses the last 5 years of flows needs 5 years before the first one it learns
  from. They may lie before the training years if the file has them. The file of Beyer et al. does. The OECD file
  does not, so there such a model starts 5 years after the first training year.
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

## Periods of several years

A dataset can hold flows that each cover several years. The periods may differ in length. Everything else in this
document applies to them too, with "period" in place of "year":

- **Name:** a period is named by its first year. The last one ends with the last evaluation year.
- **Flow:** always migrants per year, averaged over the period, so that a period of ten years and one of four can be
  compared. If some years of a period were not reported, it is the average of the others. A CSV with one row per period
  has to list everyone who moved in the whole period.
- **Past flows** are those of the periods before. A model that uses five past flows needs five periods.
- **Surges and declines** compare the migrants per year of a period with those of the period before.
- **Covariates** describe the period before the one to forecast. How its years are summed up is fixed for each of
  them, in [features.py](../deep_migration/data/features.py):

| Covariates | Value for a period | Why |
|---|---|---|
| Population, density, `gdp`, `gdp_per_capita`, `labour_force`, `women_in_labour_force`, `urban_share`, `secondary_enrolment`, `life_expectancy`, `under5_mortality`, religion, `visa_needed`, `migrant_stock`, `people_closer` (both) | The last known one | They change slowly, and the newest value is the closest to the period to forecast |
| `unemployment`, `trade_share`, `foreign_investment`, `remittances_share`, climate (all six), `conflict_deaths`, `armed_conflict`, `war` | The average of its years | They swing or happen from year to year, so that one year says little. `armed_conflict` and `war` become the share of years with one |
| `inflation`, `gdp_growth`, `population_growth` | The constant yearly rate with the same total growth | Growth builds up from year to year. An average would let one year of extreme inflation stand for the whole period |
| Distance, border, languages, colonial tie | The same in all periods | |

A country with fewer than two values in a period gets its last known one, and the median of the period if it has none.

## Flow data

`build-dataset` knows two files by their column names. Any other CSV needs the columns `origin`, `destination`, `year`
and `inflow`.

| | OECD | Beyer et al. |
|---|---|---|
| File | Export of the International Migration Database | `annual_flow_estimates_v1.0.csv` |
| What a flow is | Citizens of the origin who moved to the destination, as the destination reported it | People who moved from one country to the other, as a model estimated it. The two sexes are added up |
| Years | 1995–2023 | 1960–2024 |
| Coverage | Only destinations that report, with gaps | All pairs of 194 countries, without gaps |
| A flow of 0 | The destination reported nobody | No sign of migration in the migrant stocks |

**Look-ahead in the Beyer data:** its yearly flows are estimated from migrant stocks, which are known every ten years up
to 1990 and every four or five years after that. The years between are filled in with yearly net migration. So a flow
also contains information from later years: the one from Ukraine to Germany rises from 2018 on, years before the
war of 2022. A model that forecasts these flows well has not shown that it could have forecast them at the time.
From 1990 on, the covariate `migrant_stock` uses the UN stocks that the estimates are also made from, which makes this
stronger.

Cite: Beyer, Schewe, Abel, Warner and Campo (2026), Annual Migration Flow Estimates by Sex between all Countries since
1960, Scientific Data 13, 1389, [doi.org/10.1038/s41597-026-07983-w](https://doi.org/10.1038/s41597-026-07983-w).

**In periods:** the authors first estimate the average flow between two dates with migrant stocks: 1960, 1970, 1980,
1990, from then on every five years up to 2020, and 2024. Only then do they spread it over the years, and only
the yearly flows are published. With `--period-starts`, `build-dataset` averages these over the periods again, which
undoes most of the spreading. The stocks are those of the middle of a year, so these periods run from the middle of a
year to the middle of another. The one named 1990 is from mid-1990 to mid-1995: the years 1990 and 1995 count half each.
The one named 2020 ends in mid-2024. The flow of a period depends mostly on the stocks at its two ends, so there is much
less look-ahead than in the yearly flows.

## What each model is fed

All inputs are from the year before the forecast.

| Model | Inputs |
|---|---|
| `persistence` | Flow of the last year |
| `rolling_mean`, `rolling_median`, `linear_drift` | Flows of the last 5 years, or of fewer if tuning chooses so |
| `exponentially_weighted_mean` | Flows of the last 5 years |
| `destination_scaled_persistence` | Flow of the last year, and the growth of all flows into the destination over the last 2 years |
| `random_forest` | Flow of the last year |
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

**Covariates that start later than the flows:** `visa_needed` starts in 1973 and `foreign_investment` in 1970. The last
four models in the table learn from earlier flows too. Until such a covariate starts, they get its mean for every
corridor, and a column such as `visa_needed_known` tells them: it is 0 in these years and 1 from then on. A dataset in
which all training years come later has no such column.

## Covariates

The tables are in `deep_migration/data/gravity/tables/`, with the source of every value next to it. A model asks
for a covariate by the name below. A dataset can have years from 1961 to 2026.

| Country covariate | Unit | Years | Source, then fallback |
|---|---|---|---|
| `population` | persons | 1960–2025 | World Bank, then UN World Population Prospects |
| `population_growth`, `population_density` | %, per km² | 1960–2025 | World Bank, then UN World Population Prospects |
| `life_expectancy`, `under5_mortality` | years, per 1,000 births | 1960–2025 | World Bank, then UN World Population Prospects |
| `gdp`, `gdp_per_capita` | constant 2015 US$ | 1960–2025 | World Bank, then Penn World Table |
| `gdp_growth` | % | 1960–2025 | World Bank, then Penn World Table |
| `inflation` | % | 1960–2025 | World Bank: consumer prices, then the prices of all of GDP (GDP deflator) |
| `trade_share` | % of GDP | 1960–2025 | World Bank: national accounts, then the balance of payments, then trade in goods, scaled |
| `foreign_investment`, `remittances_share` | % of GDP | 1970–2025 | World Bank |
| `unemployment` | % | 1960–2025 | World Bank: ILO model from 1991 on, then national estimates |
| `labour_force`, `women_in_labour_force` | persons, % | 1960–2025 | World Bank: ILO model from 1990 on, then national participation rates times the people from 15 on |
| `urban_share`, `secondary_enrolment` | % | 1960/1970–2025 | World Bank |
| `conflict_deaths` | deaths in the year | 1960–2025 | UCDP Organized Violence from 1989 on, PRIO Battle Deaths before |
| `armed_conflict`, `war` | 1 from 25 and from 1,000 deaths in the year on, else 0 | 1960–2025 | UCDP Organized Violence from 1989 on, UCDP/PRIO Armed Conflict before |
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
  have, so that a change of source does not change the level. That year can be a later one. Growth rates are not
  scaled, nor are the other World Bank series, which measure nearly the same: where both exist, they are closer to the
  first series as they are. Only trade in goods is scaled, because it leaves out services.
- **Trade:** in nearly all countries, trade in goods and services is 1 to 2.3 times trade in goods alone. A fallback
  outside 0.5 to 3 times is left out, because then one of the two sources is wrong. An example is Liberia up to 1987,
  with 2% of GDP in the balance of payments and 85% for goods alone.
- **Conflict before 1989:** UCDP/PRIO lists which countries had an armed conflict or a war, and PRIO estimates how many
  people died in it. The list decides, even if the estimate is on the other side of the limit. Where PRIO only gives a
  lowest and a highest number, the geometric mean of the two counts. The deaths in a war between states are split equally
  over these states. Both sources leave out violence without a government on either side and attacks on civilians, so
  numbers before 1989 are too low where these were common, such as in Cambodia in the 1970s. In 1989–2008, where both
  kinds of data exist, they agree on `armed_conflict` in 94% and on `war` in 98% of all countries and years, and
  log(1 + deaths) has a correlation of 0.84.
- **Gaps** take the last known earlier value. If a country has none, it gets that year's median over all countries
  with a value. A later value is never used.
- **First year to learn from:** the first one with enough earlier flows for the model. For models with covariates that
  change over time it is 1961 or later, because most covariates start in 1960.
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
| `visa_needed` | 0 or 1, by year | DEMIG VISA for 1973–2013, Passport Index for 2017–2026. 2014–2016 take the value of 2013 |
| `migrant_stock` | persons born in the origin who live in the destination, by year | OECD; UN International Migrant Stock 2024 for the years before a destination reports to the OECD; World Bank Global Bilateral Migration Database (1960, 1970, 1980, 1990 and 2000) for the years before a pair's first number in those two |
| `people_closer` | persons who live closer to the origin than the destination does, by year | Computed from `population` and `distance_km` of all countries |
| `people_closer_same_direction` | the same, but people count less the further they are from the direction of the destination | Computed likewise |

**Visa:** needed means a visa, an e-visa or an electronic authorisation before the trip, or no admission at all. Not
needed means visa-free or a visa on arrival. Entry bans during the pandemic count as no admission, which raises the
share in 2021. In 2017 the source does not show electronic authorisations, so those count as visa-free that year.

**Migrant stock:** Japan, South Korea, Colombia and Costa Rica do not report to the OECD, so for them the UN comes first.
It has a number every five years, and each is used from its own year on. For some countries, such as Japan, the UN counts
foreign citizens instead of people born abroad.

The UN and the OECD leave out many pairs. These have the World Bank numbers up to 2000, and keep the last one in later
years. For pairs that the UN or the OECD lists only after 2000, the World Bank number of 2000 is much closer to the
first one listed than 0 is.

The World Bank numbers are not scaled to the UN. In some countries that had many refugees in 1990, such as Iran and
Jordan, the UN number of that year is more than five times as high. A scale would carry this difference back to 1960. A
change of source can therefore change the level, mostly between 1980 and 1990. The World Bank has one number for Serbia,
Montenegro and Kosovo together, which counts for Serbia, and one for both Sudans, which counts for Sudan. It has none for
Montenegro, Kosovo, South Sudan, Curaçao, Sint Maarten and Bonaire.

The hand-made choices are listed at the top of [pairs.py](../deep_migration/data/gravity/pairs.py) and
[visa.py](../deep_migration/data/gravity/visa.py). Twelve small territories have no known distance.

**People closer:** this is the number that the radiation model of Simini et al. (2012) uses. Neither the people of the
origin nor those of the destination are in it, nor countries exactly as far away. In the version with a direction,
people count with (1 + cos(angle)) / 2, where the angle is the one between their capital and that of the destination, as
seen from the origin (Kluge et al. 2022). An unknown distance counts as the median distance.

**Gaps:** like country covariates, yearly ones take the last known earlier value, then the median of that year. A
migrant stock that was never reported is 0. A corridor without a known distance gets the median over all corridors for
every fixed covariate.

## How far back the covariates go

The share of the 194 countries of the Beyer data that have a value in that year or an earlier one, in %. All others get
the median, or 0 for `migrant_stock`. The last two rows count pairs of these countries.

| Covariate | 1960 | 1970 | 1980 | 1990 | 1995 | 2000 | 2010 | 2020 |
|---|---|---|---|---|---|---|---|---|
| Population (all three), life expectancy, under-5 mortality, urban share | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Climate (all six) | 99–100 | 99–100 | 99–100 | 99–100 | 99–100 | 99–100 | 99–100 | 99–100 |
| `gdp`, `gdp_per_capita` | 65 | 83 | 84 | 97 | 97 | 98 | 99 | 99 |
| `gdp_growth` | 38 | 65 | 84 | 89 | 98 | 98 | 99 | 99 |
| Religion (all six) | 55 | 69 | 79 | 82 | 96 | 98 | 99 | 99 |
| `inflation` | 32 | 62 | 77 | 88 | 97 | 98 | 99 | 99 |
| `trade_share` | 54 | 66 | 75 | 86 | 94 | 95 | 97 | 98 |
| `foreign_investment` | 0 | 54 | 72 | 80 | 92 | 94 | 96 | 98 |
| `secondary_enrolment` | 0 | 19 | 74 | 81 | 85 | 92 | 97 | 99 |
| `remittances_share` | 0 | 6 | 48 | 60 | 76 | 83 | 93 | 96 |
| `conflict_deaths`, `armed_conflict`, `war` | 99 | 99 | 99 | 99 | 99 | 99 | 99 | 99 |
| `labour_force`, `women_in_labour_force` | 24 | 56 | 71 | 97 | 98 | 98 | 98–99 | 99–100 |
| `unemployment` | 1 | 11 | 33 | 58 | 97 | 97 | 99 | 99 |
| `visa_needed` | 0 | 0 | 66 | 69 | 88 | 90 | 92 | 100 |
| `migrant_stock` | 98 | 98 | 98 | 98 | 98 | 98 | 98 | 98 |

- Distance, border, languages and colonial tie are known for all these pairs and do not change over time.
- Many of the migrant stocks are 0. The last known one is above 0 for 38% of the pairs in 1960 and for 55% in 2020. These
  pairs hold 92% and 98% of all migrants in the Beyer data of that year.
- Before 1990, unemployment and the labour force come from censuses and surveys. Many countries have one every few years,
  and the last known value counts in between.
- No yearly data on visas before 1973 and on foreign investment before 1970 were found for these countries.

## Credits and licences

The tables in this repository are derived from the sources below: recoded, joined, and filled as described above. They
stay under the terms of their sources, not under the licence of the code.

| Source | Please cite | Terms |
|---|---|---|
| [World Bank](https://datatopics.worldbank.org/world-development-indicators/) | World Bank (2026), World Development Indicators | CC BY 4.0 |
| [UN Population Division](https://population.un.org/wpp/) | United Nations (2024), World Population Prospects 2024 | CC BY 3.0 IGO |
| [UN Population Division](https://www.un.org/development/desa/pd/content/international-migrant-stock) | United Nations (2024), International Migrant Stock 2024 | CC BY 3.0 IGO |
| [World Bank Global Bilateral Migration Database](https://datacatalog.worldbank.org/search/dataset/0039577) | Özden, Parsons, Schiff and Walmsley (2011), Where on Earth is Everybody? The Evolution of Global Bilateral Migration 1960–2000, World Bank Economic Review 25(1) | CC BY 4.0 |
| [OECD](https://data-explorer.oecd.org/) | OECD, International Migration Database | [OECD terms](https://www.oecd.org/en/about/terms-conditions.html), by default CC BY 4.0 |
| [Penn World Table 11.0](https://www.rug.nl/ggdc/productivity/pwt/) | Feenstra, Inklaar and Timmer (2015), The Next Generation of the Penn World Table, American Economic Review 105(10) | CC BY 4.0 |
| [UCDP](https://ucdp.uu.se/downloads/) | Uppsala Conflict Data Program, Organized Violence dataset 26.1; Davies, Pettersson and Öberg (2026), Organized violence 1989–2025, and violent political protests, Journal of Peace Research | CC BY 4.0 |
| [UCDP/PRIO](https://ucdp.uu.se/downloads/) | UCDP/PRIO Armed Conflict Dataset 26.1; Gleditsch, Wallensteen, Eriksson, Sollenberg and Strand (2002), Armed Conflict 1946–2001: A New Dataset, Journal of Peace Research 39(5) | CC BY 4.0 |
| [PRIO](https://www.prio.org/data/1) | PRIO Battle Deaths Dataset 3.1; Lacina and Gleditsch (2005), Monitoring Trends in Global Combat: A New Dataset of Battle Deaths, European Journal of Population 21(2–3) | The page names no terms |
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
