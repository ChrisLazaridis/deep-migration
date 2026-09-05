# Canonical rolling final report

This directory is a **derived, read-only reporting layer**.
The canonical scientific artifacts remain in the parent Results directory.

## Integrity

- Audit schema: `methodology_v2_rolling_completion_audit_v1`
- Audit complete: `True`
- Planned units: `345`
- Terminal units: `345`
- Incomplete units: `0`
- Finalization schema: `methodology_v2_evaluation_finalization_v1`
- Divergence records: `50`

## Primary global bilateral rankings

Rankings below use the canonical five-seed aggregate where applicable and the deterministic estimate for seed-invariant rules.

### WAPE (lower is better)

1. **random_forest** — 0.360204 ± 0.000089
2. **gm_large/comparison** — 0.369679
3. **persistence/persistence** — 0.372980
4. **exponentially_weighted_mean_5/exponentially_weighted_mean_5** — 0.377432
5. **minakawa_mlp_rich** — 0.391189 ± 0.004278

### CPC (higher is better)

1. **random_forest** — 0.811151 ± 0.000052
2. **persistence/persistence** — 0.809382
3. **gm_large/comparison** — 0.802674
4. **exponentially_weighted_mean_5/exponentially_weighted_mean_5** — 0.797294
5. **minakawa_mlp_rich** — 0.793400 ± 0.004846

### Log_RMSE (lower is better)

1. **exponentially_weighted_mean_5/exponentially_weighted_mean_5** — 0.585513
2. **gm_large/comparison** — 0.604335
3. **minakawa_mlp_rich** — 0.607229 ± 0.002192
4. **rolling_mean_3/rolling_mean_3** — 0.612782
5. **persistence/persistence** — 0.613823

### Flow_Weighted_Log_MAE (lower is better)

1. **persistence/persistence** — 0.532598
2. **random_forest** — 0.543993 ± 0.000089
3. **gm_large/comparison** — 0.567348
4. **minakawa_mlp_rich** — 0.577564 ± 0.020928
5. **exponentially_weighted_mean_5/exponentially_weighted_mean_5** — 0.579910

### Surge_F1 (higher is better)

1. **fusion/rf_distill_knockout_tower_c** — 0.438581 ± 0.010259
2. **fusion/rolling_knockout_tower_c** — 0.423865 ± 0.005441
3. **rolling_mean_5/rolling_mean_5** — 0.410617
4. **rolling_median_5/rolling_median_5** — 0.405608
5. **fusion/rolling** — 0.385490 ± 0.020355

### RMSE (lower is better)

1. **exponentially_weighted_mean_5/exponentially_weighted_mean_5** — 8,317.798
2. **random_forest** — 8,344.005 ± 1.115191
3. **rolling_mean_3/rolling_mean_3** — 8,485.556
4. **rolling_mean_5/rolling_mean_5** — 8,637.611
5. **rolling_median_5/rolling_median_5** — 8,662.414

### R2 (higher is better)

1. **exponentially_weighted_mean_5/exponentially_weighted_mean_5** — 0.450115
2. **random_forest** — 0.446644 ± 0.000148
3. **rolling_mean_3/rolling_mean_3** — 0.427710
4. **rolling_mean_5/rolling_mean_5** — 0.407016
5. **rolling_median_5/rolling_median_5** — 0.403606

## Fusion parent metrics

| Metric | Rolling | RF-distill |
|---|---:|---:|
| WAPE | 0.864773 | 0.994607 |
| CPC | 0.678000 | 0.641745 |
| Log_RMSE | 0.724632 | 0.733977 |
| Flow_Weighted_Log_MAE | 0.644563 | 0.691157 |
| Surge_F1 | 0.385490 | 0.346007 |
| RMSE | 18,958.163 | 23,974.543 |
| R2 | -2.177822 | -3.761136 |

## Paired Fusion rolling − RF-distill deltas

These are summaries of the canonical per-seed paired point deltas. The CSV retains each seed's canonical corridor-bootstrap SE/CI.

| Metric | Mean delta across seeds | Sample SD | N |
|---|---:|---:|---:|
| WAPE | -0.129833 | 0.156955 | 5 |
| CPC | 0.036256 | 0.037721 | 5 |
| Log_RMSE | -0.009345 | 0.020722 | 5 |
| Flow_Weighted_Log_MAE | -0.046594 | 0.022123 | 5 |
| Surge_F1 | 0.039483 | 0.017730 | 5 |
| RMSE | -5,016.380 | 11,378.074 | 5 |
| R2 | 1.583314 | 4.119827 | 5 |

## Files

- Source audit: `ROLLING_COMPLETION_AUDIT.json`
- Source finalization: `ROLLING_FINALIZATION.json`
- `tables/` contains flattened canonical CSVs.
- `plots/` contains derived PNG figures.
- `REPORT_MANIFEST.json` records SHA-256 hashes for all generated outputs.

Generated files:

- `plots/fusion_rolling_minus_rf_distill.png`
- `plots/global_CPC.png`
- `plots/global_Flow_Weighted_Log_MAE.png`
- `plots/global_Log_RMSE.png`
- `plots/global_R2.png`
- `plots/global_RMSE.png`
- `plots/global_Surge_F1.png`
- `plots/global_WAPE.png`
- `plots/knockout_delta_CPC.png`
- `plots/knockout_delta_Log_RMSE.png`
- `plots/knockout_delta_Surge_F1.png`
- `plots/knockout_delta_WAPE.png`
- `plots/per_year_CPC.png`
- `plots/per_year_Log_RMSE.png`
- `plots/per_year_Surge_F1.png`
- `plots/per_year_WAPE.png`
- `tables/canonical_global_metrics_by_model_identity.csv`
- `tables/comparable_mass_metrics.csv`
- `tables/condition_coverage.csv`
- `tables/controlled_ablation_results.csv`
- `tables/decline_metrics.csv`
- `tables/deterministic_naive_baselines.csv`
- `tables/divergence_inventory.csv`
- `tables/global_metrics_all_models_long.csv`
- `tables/global_primary_metrics_long.csv`
- `tables/global_primary_metrics_wide.csv`
- `tables/learned_comparison_models.csv`
- `tables/learned_principal_models.csv`
- `tables/model_metadata.csv`
- `tables/model_year_inventory.csv`
- `tables/paired_comparison_inventory.csv`
- `tables/paired_comparisons_summary.csv`
- `tables/per_year_metrics.csv`
- `tables/scientific_bilateral_diagnostics.csv`
- `tables/scientific_bilateral_metrics.csv`
- `tables/scientific_bilateral_sets.csv`
- `tables/scientific_comparable_mass_tables.csv`
- `tables/scientific_corridor_metrics.csv`
- `tables/scientific_destination_total_diagnostics.csv`
- `tables/scientific_world_tables.csv`
- `tables/secondary_ensembles_inventory.csv`
- `tables/seed_aggregates_all.csv`
- `tables/seed_coverage.csv`
- `tables/surge_metrics.csv`
- `tables/unpaired_comparisons.csv`
- `tables/unpaired_comparisons_raw.csv`
