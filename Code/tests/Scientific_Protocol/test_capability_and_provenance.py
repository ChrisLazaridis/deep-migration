import csv
import dataclasses
import json

import numpy as np
import pytest

from Scientific_Protocol.artifacts import ArtifactError
from Scientific_Protocol.constants import DEVELOPMENT_FOLDS, LOCKED_SEARCH_SPACES
from Scientific_Protocol.folds import FoldAdapterCapability, build_fold_artifacts
from Scientific_Protocol.scoped_data import NodeUniverseManifest, ScopedRepository, compare_node_order_to_tensors
from build_data import write_causal_mask_artifacts


def _fixture(root):
    years = list(range(1995, 2019))
    n = 3
    raw = np.full((len(years), n, n), np.nan, dtype=np.float64)
    observed = np.zeros_like(raw, dtype=bool)
    raw[:, 0, 1] = 2.0; observed[:, 0, 1] = True
    raw[1, 1, 2] = 0.0; observed[1, 1, 2] = True  # observed zero is still observed
    legacy = np.zeros_like(raw)
    legacy[:, 0, 1] = 2.0
    inference = np.ones((n, n), dtype=bool); np.fill_diagonal(inference, False)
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
    return NodeUniverseManifest.from_labels(labels, "test")


def test_adapter_capability_has_no_scoring_or_validation_handles(tmp_path):
    manifest = _fixture(tmp_path)
    repository = ScopedRepository(tmp_path, node_universe=manifest)
    bundle = build_fold_artifacts(repository, DEVELOPMENT_FOLDS[0])
    capability = bundle.adapter_capability()
    assert isinstance(capability, FoldAdapterCapability)
    assert not hasattr(capability, "metric_eligible")
    assert not hasattr(capability, "open_scoring")
    forbidden_types = {"ScoringView", "ScopedRepository", "FoldScorer"}
    for field in dataclasses.fields(capability):
        assert field.name not in {"_sealed_scoring", "metric_eligible", "repository", "scorer"}
        assert type(getattr(capability, field.name)).__name__ not in forbidden_types
    assert not any(value == 999999 for value in np.asarray(capability.training.raw_targets).reshape(-1))
    assert capability.validation_year == 2016


def test_reporting_uses_observation_not_positive_fallback(tmp_path):
    manifest = _fixture(tmp_path)
    repository = ScopedRepository(tmp_path, node_universe=manifest)
    bundle = build_fold_artifacts(repository, DEVELOPMENT_FOLDS[0])
    # The observed zero at 1996 is reportable; the corridor with no observed
    # historical value is not reportable even though legacy state is finite.
    assert bundle.reporting_expectation_mask[1, 2]
    assert not bundle.reporting_expectation_mask[2, 0]


def test_real_metadata_builder_hashes_source_and_tensor_order(tmp_path):
    metadata = tmp_path / "iso.csv"
    metadata.write_text("Country,Alpha-3 code\nA,AAA\nB,BBB\nC,CCC\n", encoding="utf-8")
    manifest = NodeUniverseManifest.from_metadata_source(metadata, labels=("CCC", "AAA", "BBB"))
    assert manifest.source_file_sha256
    assert manifest.ordering_logic == "validated_tensor_order_against_metadata_source"
    audit = compare_node_order_to_tensors(manifest, tmp_path, tensor_names=())
    assert audit["node_order_hash"] == manifest.node_order_hash


def test_inference_mask_requires_future_safe_provenance_for_real_manifest(tmp_path):
    manifest = _fixture(tmp_path)
    metadata = tmp_path / "iso.csv"
    metadata.write_text("Alpha-3 code\nAAA\nBBB\nCCC\n", encoding="utf-8")
    real_manifest = NodeUniverseManifest.from_metadata_source(metadata, labels=manifest.labels)
    with pytest.raises(ArtifactError, match="future-safe provenance"):
        ScopedRepository(tmp_path, node_universe=real_manifest)


def test_tower_c_regularizers_are_log_uniform():
    assert LOCKED_SEARCH_SPACES["tower_c"]["variance_weight"]["log"] is True
    assert LOCKED_SEARCH_SPACES["tower_c"]["covariance_weight"]["log"] is True
