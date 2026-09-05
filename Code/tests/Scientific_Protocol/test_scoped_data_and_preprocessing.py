import json

import numpy as np
import pytest

from Scientific_Protocol.artifacts import ArtifactError, sha256_json
from Scientific_Protocol.constants import DEVELOPMENT_FOLDS
from Scientific_Protocol.folds import build_fold_artifacts
from Scientific_Protocol.preprocessing import FittedPreprocessorBundle
from Scientific_Protocol.scoped_data import NodeUniverseManifest, ScopedRepository
from build_data import write_causal_mask_artifacts


def _write_graph(root):
    years = list(range(1995, 2024))
    n = 3
    inference = np.ones((n, n), dtype=bool)
    np.fill_diagonal(inference, False)
    raw = np.full((len(years), n, n), np.nan, dtype=np.float64)
    observed = np.zeros_like(raw, dtype=bool)
    for t, year in enumerate(years):
        raw[t, 0, 1] = 10 + t
        raw[t, 1, 0] = 5 + t
        observed[t, 0, 1] = observed[t, 1, 0] = True
        if year >= 2019:
            raw[t, 2, 0] = 9999999
            observed[t, 2, 0] = True
    legacy = np.where(observed, raw, 0.0)
    np.save(root / "bilateral_target_flows.npy", raw)
    np.save(root / "bilateral_target_observed_mask.npy", observed)
    np.save(root / "adj_matrices.npy", legacy)
    np.save(root / "inference_edge_mask.npy", inference)
    np.save(root / "world_inflow_totals.npy", np.ones((len(years), n)))
    np.save(root / "world_inflow_available_mask.npy", np.ones((len(years), n), dtype=bool))
    labels = ("AAA", "BBB", "CCC")
    np.save(root / "node_labels.npy", np.asarray(labels))
    static_universe = root / "static_prediction_universe.npy"
    np.save(static_universe, inference)
    write_causal_mask_artifacts(
        flows=raw, observed_mask=observed, static_prediction_universe=inference,
        years=years, node_labels=labels, output_root=root / "causal_masks_v1",
        input_flow_path=root / "bilateral_target_flows.npy",
        observation_mask_path=root / "bilateral_target_observed_mask.npy",
        static_prediction_universe_path=static_universe,
        node_order_path=root / "node_labels.npy", cutoffs=(2015, 2016, 2017),
    )
    manifest = NodeUniverseManifest.from_labels(labels, "country_metadata_fixture")
    (root / "node_universe_manifest.json").write_text(json.dumps(manifest.to_dict()))


def test_fold_reads_only_development_and_seals_validation_truth(tmp_path):
    _write_graph(tmp_path)
    repository = ScopedRepository(tmp_path, node_universe=NodeUniverseManifest.from_json(tmp_path / "node_universe_manifest.json"))
    bundle = build_fold_artifacts(repository, DEVELOPMENT_FOLDS[0])
    assert bundle.fold_manifest.no_outer_test_access
    assert bundle.training.years[-1] == 2015
    assert bundle.prediction.target_year == 2016
    with pytest.raises(AttributeError):
        _ = bundle.prediction.raw_targets
    with pytest.raises(ArtifactError):
        bundle.open_scoring(predictions_materialized=False)
    scoring = bundle.open_scoring(predictions_materialized=True)
    assert scoring.validation_year == 2016
    with pytest.raises(ArtifactError):
        repository.load_year_slice("raw_targets", 2019, 2019)
    assert "2019" not in bundle.fold_manifest.data_hash


def test_preprocessor_never_refits_validation_and_is_invariant_to_validation_values():
    fit = np.array([[1.0, 2.0], [3.0, 4.0]])
    preprocessor = FittedPreprocessorBundle.fit(fit, feature_names=("a", "b"), fit_years=(1995, 2015))
    validation = np.array([[5.0, 6.0]])
    transformed = preprocessor.transform(validation, feature_names=("a", "b"))
    poisoned = preprocessor.transform(np.array([[500000.0, -100000.0]]), feature_names=("a", "b"))
    assert not np.array_equal(transformed, poisoned)
    np.testing.assert_allclose(preprocessor.mean, [2.0, 3.0])
    with pytest.raises(ArtifactError):
        preprocessor.fit_transform(validation)
    with pytest.raises(ArtifactError):
        preprocessor.transform(validation, feature_names=("b", "a"))
