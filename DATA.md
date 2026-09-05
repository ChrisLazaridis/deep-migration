# Data

This document summarizes the datasets and derived artifacts used by the undergraduate thesis project **Deep Migration**.

## Distribution

The raw datasets and frozen experiment data artifacts are **not distributed through the Git repository**.

A clean clone therefore does not contain:

```text
Data/
Code/Graph_data/
Code/Gravity/csvs/
```

These paths are intentionally ignored by Git. Users who want to execute data-dependent validation, HPO, training, or evaluation must reconstruct or provide the required inputs locally.

The repository does include publication-facing derived results under:

```text
Results/oecd_temporal_migration/reporting/
```

## Primary Migration Data

The forecasting target is derived from **OECD B.1 annual inflows of foreign population by nationality into a reporting destination**.

The graph representation uses:

```text
CITIZENSHIP -> REF_AREA
```

The nationality field should therefore not be interpreted as a previous-residence origin in a conventional origin–destination migration matrix.

The expected raw project inputs include:

```text
Data/OECD.csv
Data/OECD_Stocks.csv
Data/Iso_code_lookup.csv
Data/Gravity/raw_downloads/
```

## Supporting Covariates

The forecasting models use additional demographic, economic, geographic, policy, conflict, and cultural variables.

### Economic and demographic data

- World Bank / World Development Indicators
- Penn World Table
- OECD stock data
- additional annual socioeconomic indicators used by the gravity feature set

### Geographic and bilateral data

- CEPII distance and contiguity information
- common-language and historical relationship indicators
- static bilateral resistance features

### Policy data

- DEMIG migration-policy information
- Passport Index-derived policy / mobility information

### Conflict data

- UCDP organized-violence data

### Cultural data

- World Religion Database / WRP-derived religion features

## Frozen Graph Artifacts

When available locally, `Code/Graph_data/` contains the graph representation and masks required by the forecasting protocol.

The thesis graph contract covers:

- **1995–2023**
- **221 nodes**
- **38 reporting destinations**
- **8,360 inference corridors**

The artifact set includes target values, observation masks, causal training masks, node labels, inference masks, evaluation artifacts, and provenance metadata.

Causal masks used for model development are available only through **2018**, keeping the 2019–2023 outer evaluation horizon separate from development.

## Gravity Serving Data

The thesis experiments use versioned serving artifacts expected under:

```text
Code/Gravity/csvs/
```

The principal files are:

- `gravity_dataset_C_annual.csv`
- `gravity_culture_religion.csv`
- `gravity_geo_matrix.csv`
- `gravity_resistance_static.csv`
- `gravity_policy_dynamic.csv`

## Temporal Use of Data

For target year `Y`, model inputs and preprocessing may use observations dated only through `Y-1`.

Future target years are not used to construct features for an earlier prediction.

After all predictions for year `Y` are produced, the observed data for `Y` may become part of the history available when forecasting `Y+1`.

Model predictions themselves are never recursively inserted as observations.

## Missingness

Missing values are handled according to the source-specific preprocessing implemented in the repository.

One retained modeling assumption is that missing `OBS_VALUE` entries in the OECD stock loader are converted to zero after source metadata are recorded.

Missing observations in the primary migration target remain distinct from observed zero through the graph and evaluation masks.

## Reproducibility and Provenance

Some upstream datasets can change over time or may no longer be exactly reproducible from their original APIs.

The thesis experiments therefore use frozen/versioned serving artifacts and provenance records as the reference inputs for reproducing the reported runs.

Historical provenance manifests may contain absolute paths from the original compute environment. Those paths are metadata only and are not runtime requirements.

## Licensing

The repository's MIT license applies to the **project source code**, not to the external datasets listed above.

Users are responsible for obtaining any required permissions and complying with each data provider's terms, attribution requirements, and redistribution restrictions.
