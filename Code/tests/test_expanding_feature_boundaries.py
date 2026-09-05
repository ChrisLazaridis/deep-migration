from __future__ import annotations

import numpy as np

from Training.expanding_features import ExpandingFeatureBuilder
from Training.scope import ExpandingTrainingScope
from Tuning.families import required_sources_for_family


def _scope() -> ExpandingTrainingScope:
    node_count = 4
    years = tuple(range(1995, 2000))
    raw = np.ones((len(years), node_count, node_count), dtype=np.float64)
    observed = np.ones_like(raw, dtype=bool)
    diagonal = np.arange(node_count)
    raw[:, diagonal, diagonal] = 0.0
    observed[:, diagonal, diagonal] = False
    inference = ~np.eye(node_count, dtype=bool)
    return ExpandingTrainingScope(
        target_year=2000,
        cutoff_year=1999,
        years=years,
        raw_targets=raw,
        observed_mask=observed,
        finite_state=raw.copy(),
        training_edge_mask=inference,
        reporting_expectation_mask=inference,
        inference_mask=inference,
        node_labels=tuple(f"N{index}" for index in range(node_count)),
    )


def test_expanding_builder_respects_family_source_boundaries(tmp_path):
    scope = _scope()
    builder = ExpandingFeatureBuilder(tmp_path)
    families = (
        "tower_a", "tower_b", "tower_c", "random_forest",
        "minakawa_ggae_gravity", "minakawa_mlp_paper", "minakawa_mlp_rich", "fusion",
        "deterministic_baselines",
    )

    for family in families:
        result = builder.build(family=family, scope=scope, validation_year=2000)
        assert set(result.source_reads) == set(required_sources_for_family(family))


def test_canonical_minakawa_features_stop_at_cutoff(monkeypatch, tmp_path):
    requested_years = []

    def fake_minakawa(*, node_labels, feature_year, lag_state, variant):
        requested_years.append(int(feature_year))
        node_count = len(node_labels)
        return (
            {variant: np.zeros((node_count, 1), dtype=np.float32)},
            {variant: np.zeros((node_count, node_count, 1), dtype=np.float32)},
        )

    monkeypatch.setattr(
        "Comparison.features.build_minakawa_year_features", fake_minakawa,
    )
    builder = ExpandingFeatureBuilder(tmp_path)
    builder.build(
        family="minakawa_ggae_gravity",
        scope=_scope(),
        validation_year=2000,
    )

    assert requested_years == [1995, 1996, 1997, 1998, 1999]
    assert max(requested_years) < 2000
