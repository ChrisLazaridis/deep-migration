# Methodology

This document summarizes the experimental methodology used in the undergraduate thesis project **Deep Migration**.

## Forecasting Task

The task is annual prediction of OECD B.1 inflows of foreign population by nationality into a reporting destination.

A graph edge is represented as:

```text
CITIZENSHIP -> REF_AREA
```

Missing target observations remain distinct from observed zero.

## Temporal Protocol

The project uses a retrospective fixed-snapshot temporal forecasting protocol.

For target year `Y`:

1. model history and preprocessing use information dated only through `Y-1`;
2. target-year truth remains unavailable while predictions for `Y` are produced;
3. future years `> Y` are unavailable to feature construction;
4. after prediction, observed target-year data may be added to the history used for the next year;
5. model predictions are never inserted into later observed history.

Historical development uses validation targets in **2016, 2017, and 2018**.

The outer evaluation horizon is:

```text
2019–2023
```

with fresh target-local fitting for each year.

## Model System

### Tower A — Graph representation

Tower A uses temporal graph snapshots and causal graph-derived structural features.

### Tower B — Node/context representation

Tower B uses annual economic, conflict, social, and cultural information associated with the participating countries.

### Tower C — Dyadic/state representation

Tower C uses bilateral resistance, geographic, policy, stock, and state-related features.

### Fusion

Fusion combines the learned representations using a residual fusion architecture and learned gating.

Two Fusion training conditions are implemented:

- `rolling`
- `rf_distill`

The public controlled knockout experiments retain:

- Tower-B knockout
- Tower-C knockout

Tower A remains part of the parent Fusion architecture.

## Comparison Models

The experimental benchmark includes:

- Random Forest
- Minakawa-style GGAE/gravity comparison
- Minakawa MLP variants
- GM-Large gravity comparison
- deterministic temporal baselines such as persistence and rolling summaries

## Hyperparameter Optimization

Hyperparameter optimization is performed only on historical development folds.

Fusion uses a paired search protocol across its training conditions so that comparable configurations share the same sampled architecture/hyperparameter proposal where required by the experiment.

Final outer-test models are trained using the selected historical configurations.

## Rolling Evaluation

For each target year:

```text
fit using history through Y-1
        ↓
predict all target-year corridors
        ↓
open target-year truth
        ↓
score predictions
        ↓
advance observed history
```

This ordering prevents target-year truth from influencing same-year model fitting or prediction.

## Metrics

The evaluation includes conventional regression, overlap, log-space, directional, and event-oriented metrics.

Examples include:

- MAE
- MSE
- RMSE
- R²
- WAPE
- CPC
- log-MAE
- log-RMSE
- flow-weighted log-MAE
- surge precision / recall / F1
- decline precision / recall / F1

The surge/decline threshold used by the project is **0.35 in log space**.

Evaluation also includes per-year results, seed aggregation, comparable-mass diagnostics, and paired comparisons where the experimental design permits them.

## Reproducibility

The project fixes:

- temporal cutoffs
- model and HPO seeds
- evaluation years
- target masks
- graph universe
- model search spaces
- selected historical configurations
- evaluation metric definitions

The five outer seeds used for stochastic models are:

```text
101, 202, 303, 404, 505
```

## Limitations

- The experiments are retrospective rather than real-time operational forecasts.
- Historical upstream datasets may be revised after the period being modeled.
- The repository does not reconstruct the exact publication vintage of every external database for every historical year.
- The 2019–2023 evaluation period contains major distribution shifts, including the COVID-19 pandemic and the war in Ukraine.
- Missingness and data availability differ by source and country.
