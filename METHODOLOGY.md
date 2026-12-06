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

Fusion on `main` learns a gate over the concatenated B/C backbone and adds a bounded residual from Tower A. Both prediction heads read the fused representation and the rolling-reference features.

Two Fusion training conditions are implemented:

- `rolling`
- `rf_distill`

The controlled experiments remove Tower B or Tower C under each Fusion training condition. A removed tower contributes no module, weights, or representation to the ablated fit. The surviving B/C representation goes directly to the residual fusion path, and the projection and head input sizes follow its width. Tower A participates in each condition.

The committed reporting tables describe the historical thesis runs. Corrected runs have their own output directory.

## Comparison Models

The experimental benchmark includes:

- Random Forest
- Class-balanced logistic regression for direct binary surge detection using the same one-year lagged log flow available to Random Forest
- Minakawa-style GGAE/gravity comparison
- Minakawa MLP variants
- GM-Large gravity comparison
- deterministic temporal baselines such as persistence and rolling summaries

## Hyperparameter Optimization

Hyperparameter optimization uses only the historical development folds. The benchmark models with a search space, including the direct surge classifier, require completed selections before a managed experiment starts.

Tower A/B/C and Fusion default to versioned design settings. Their respective budgets are 100, 50, and 100 epochs for the towers and 25 burn-in plus 50 post-burn-in epochs for each Fusion condition. The archived reports do not provide the selected settings from the thesis runs.

Optional neural HPO uses paired Fusion proposals and chooses a winner for each condition. The final fits use those selections when the complete compatible neural set is available. The resolved selection source and epoch budgets are recorded with the rolling roster.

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

The classifier is trained on the indicator that current log flow exceeds previous log flow by more than `0.35`. It selects the regularization parameter by mean development-fold surge F1 and uses `0.5` as the probability cutoff. Its surge results use the same observed-lag bilateral cohort as the other models. Missing observations carry forward the last known flow for that classifier. The classifier contributes surge probabilities, decisions, and event metrics.

Evaluation also includes per-year results, seed aggregation, comparable-mass diagnostics, and paired comparisons where the experimental design permits them.

## Reproducibility

The project fixes:

- temporal cutoffs
- model and HPO seeds
- evaluation years
- target masks
- graph universe
- model search spaces
- fixed neural settings or selected historical configurations and their source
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
