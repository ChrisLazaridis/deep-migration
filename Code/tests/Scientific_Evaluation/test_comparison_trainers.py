from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Comparison import features as comparison_features
from Comparison.features import ComparisonFeatureBundle, GM_BASE_COLUMNS
from Comparison.intake import SelectedComparisonConfiguration
from Comparison.io import joblib_load_checked
from Comparison.paths import ComparisonRunLayout
from Comparison.repository_backend import RepositoryComparisonBackend
from Comparison.trainers.gm_large import train_gm_large
from Comparison.trainers.minakawa import train_minakawa
from Comparison.trainers.random_forest import train_random_forest
from Scientific_Protocol.artifacts import ArtifactError, sha256_json
from Scientific_Protocol.constants import MODEL_INTERFACE_VERSION
from Scientific_Protocol.model_io import load_model


def _selected(family: str) -> SelectedComparisonConfiguration:
    common = {
        "encoder_layers": 1,
        "learning_rate": 0.001,
        "weight_decay": 1e-6,
        "dropout": 0.0,
        "feature_lag": 1,
        "mlp_depth": 3,
        "encoder_activation": "relu",
    }
    parameters = {
        "minakawa_ggae_gravity": {**common, "embedding_dim": 4},
        "minakawa_mlp_paper": {
            **common,
            "embedding_dim": 4,
            "hidden_width": 16,
        },
        "minakawa_mlp_rich": {
            **common,
            "embedding_dim": 8,
            "hidden_width": 32,
        },
        "random_forest": {
            "n_estimators": 1000,
            "criterion": "squared_error",
            "bootstrap": True,
            "max_depth": 8,
            "min_samples_leaf": 1,
            "min_samples_split": 2,
            "max_features": 1.0,
            "max_samples": 0.6,
        },
    }[family]
    return SelectedComparisonConfiguration(
        family=family,
        parameters=MappingProxyType(parameters),
        parameters_hash=sha256_json(parameters),
        record_hash=sha256_json({"family": family, "record": True}),
        artifact_path=f"selection/{family}.json",
        artifact_hash="a" * 64,
        epoch_budget=1 if family.startswith("minakawa_") else None,
        model_interface_version=MODEL_INTERFACE_VERSION,
    )


@pytest.fixture()
def bounded_inputs():
    years = (2016, 2017, 2018)
    n = 3
    mask = ~np.eye(n, dtype=bool)
    raw = np.stack(
        [
            np.where(mask, 1.0 + index + np.arange(n)[:, None], np.nan)
            for index in range(len(years))
        ]
    )
    observed = np.broadcast_to(mask, raw.shape).copy()
    state = np.nan_to_num(raw, nan=0.0)
    scope = SimpleNamespace(
        training_edge_mask=mask,
        observed_mask=observed,
        raw_targets=raw,
        finite_state=state,
    )
    rng = np.random.default_rng(4)
    minakawa_nodes = {
        "ggae_gravity": rng.normal(size=(3, n, 1)),
        "mlp_paper": rng.normal(size=(3, n, 1)),
        "mlp_rich": rng.normal(size=(3, n, 20)),
    }
    minakawa_edges = {
        "ggae_gravity": rng.normal(size=(3, n, n, 1)),
        "mlp_paper": rng.normal(size=(3, n, n, 1)),
        "mlp_rich": rng.normal(size=(3, n, n, 7)),
    }
    gm_rows = []
    for year in years[1:]:
        for source, destination in zip(*np.where(mask)):
            gm_rows.append(
                {
                    "Year": year,
                    "period": str(year),
                    "True_Log": float(np.log1p(2 + source + destination)),
                    **{
                        column: float(1 + source + destination)
                        for column in GM_BASE_COLUMNS
                    },
                }
            )
    rf_x = np.arange(12, dtype=float).reshape(-1, 1) / 10
    rf_y = 0.2 + 0.8 * rf_x.reshape(-1)
    features = ComparisonFeatureBundle(
        years=years,
        node_labels=("A", "B", "C"),
        rf_x=rf_x,
        rf_y=rf_y,
        rf_years=np.repeat([2017, 2018], 6),
        minakawa_nodes=minakawa_nodes,
        minakawa_edges=minakawa_edges,
        minakawa_preprocessors={},
        gm_panel=pd.DataFrame(gm_rows),
        feature_hash="b" * 64,
        contracts={},
    )
    return scope, features


@pytest.mark.parametrize(
    "family",
    (
        "minakawa_ggae_gravity",
        "minakawa_mlp_paper",
        "minakawa_mlp_rich",
    ),
)
def test_actual_bounded_minakawa_variants(
    tmp_path: Path, bounded_inputs, family: str
):
    scope, features = bounded_inputs
    checkpoint = tmp_path / family / "model.pt"
    log = tmp_path / family / "training.json"
    manifest = train_minakawa(
        family=family,
        seed=101,
        selected=_selected(family),
        features=features,
        scope=scope,
        checkpoint_path=checkpoint,
        log_path=log,
        device="cpu",
        run_identity_hash="c" * 64,
    )
    payload = load_model(checkpoint)
    assert payload["family"] == family
    assert payload["seed"] == 101
    assert manifest["final_epoch_budget"] == 1
    assert manifest["validation_used"] is False
    assert manifest["test_accessed"] is False
    assert manifest["objective"] == "MSE_log1p_flow"


def test_actual_bounded_rf_exact_contract(tmp_path: Path, bounded_inputs):
    _, features = bounded_inputs
    checkpoint = tmp_path / "rf" / "model.joblib"
    log = tmp_path / "rf" / "training.json"
    manifest = train_random_forest(
        seed=202,
        selected=_selected("random_forest"),
        features=features,
        checkpoint_path=checkpoint,
        log_path=log,
        run_identity_hash="c" * 64,
        n_jobs=1,
    )
    payload = joblib_load_checked(checkpoint)
    assert payload["estimator"].n_estimators == 1000
    assert payload["estimator"].random_state == 202
    assert payload["feature_columns"] == ["lag_log1p_flow"]
    assert manifest["selected_parameters"]["criterion"] == "squared_error"
    assert manifest["validation_used"] is False


def test_actual_bounded_gm_is_one_deterministic_fit(tmp_path: Path, bounded_inputs):
    _, features = bounded_inputs
    checkpoint = tmp_path / "gm" / "model.joblib"
    log = tmp_path / "gm" / "training.json"
    manifest = train_gm_large(
        features=features,
        checkpoint_path=checkpoint,
        log_path=log,
        run_identity_hash="c" * 64,
    )
    payload = joblib_load_checked(checkpoint)
    first = payload["estimator"].predict(
        features.gm_panel[list(GM_BASE_COLUMNS)]
        .assign(period=features.gm_panel["period"])
        .pipe(lambda frame: pd.get_dummies(frame, columns=["period"], dtype=float))
        .reindex(columns=payload["design_columns"], fill_value=0.0)
        .to_numpy()
    )
    second = payload["estimator"].predict(
        features.gm_panel[list(GM_BASE_COLUMNS)]
        .assign(period=features.gm_panel["period"])
        .pipe(lambda frame: pd.get_dummies(frame, columns=["period"], dtype=float))
        .reindex(columns=payload["design_columns"], fill_value=0.0)
        .to_numpy()
    )
    assert np.array_equal(first, second)
    assert manifest["seed"] is None
    assert manifest["seed_invariant"] is True
    assert manifest["n_runs"] == 1


def _comparison_backend_fixture(tmp_path: Path, bounded_inputs):
    scope, features = bounded_inputs
    scope.cutoff_year = 2018
    scope.years = features.years
    scope.training_row_count = int(scope.observed_mask.sum())
    scope.data_hash = "1" * 64
    scope.node_order_hash = "2" * 64
    scope.training_mask_hash = "3" * 64
    scope.reporting_mask_hash = "4" * 64
    scope.inference_universe_hash = "5" * 64
    selected = {
        family: _selected(family)
        for family in (
            "minakawa_ggae_gravity",
            "minakawa_mlp_paper",
            "minakawa_mlp_rich",
            "random_forest",
        )
    }
    intake = SimpleNamespace(
        selected=selected,
        identity_payload=lambda: {
            "production_eligible": True,
            "test_fixture": False,
            "outer_test_accessed": False,
        },
    )
    layout = ComparisonRunLayout.from_roots(
        weights_root=tmp_path / "weights",
        results_root=tmp_path / "results",
        comparison_run_id="fixture_preflight",
    )
    backend = RepositoryComparisonBackend(
        graph_dir=tmp_path, intake=intake, layout=layout
    )
    backend.prepare = lambda: (scope, features)
    return backend, layout, scope, features, selected


def test_comparison_feature_builder_materializes_all_minakawa_variants(
    monkeypatch: pytest.MonkeyPatch,
):
    years = (2016, 2017, 2018)
    labels = ("A", "B", "C")
    mask = ~np.eye(len(labels), dtype=bool)
    state = np.ones((len(years), len(labels), len(labels)), dtype=float)
    scope = SimpleNamespace(
        cutoff_year=2018,
        years=years,
        node_labels=labels,
        raw_targets=state.copy(),
        observed_mask=np.ones_like(state, dtype=bool),
        finite_state=state,
        training_edge_mask=mask,
        feature_hash="s" * 64,
    )
    calls = []

    def fake_rf_feature_rows(**_kwargs):
        rows = len(years)
        return pd.DataFrame({
            **{
                name: np.arange(rows, dtype=float)
                for name in comparison_features.RF_FEATURE_COLUMNS
            },
            "target_available": np.ones(rows, dtype=bool),
            "target_log": np.arange(rows, dtype=float),
            "year": np.asarray(years, dtype=np.int64),
        })

    def fake_minakawa_year_features(*, node_labels, feature_year, lag_state, variant=None):
        del feature_year, lag_state
        calls.append(variant)
        nodes = {
            name: np.full(
                (len(node_labels), len(comparison_features.MINAKAWA_NODE_FEATURE_ORDER[name])),
                float(len(calls)),
            )
            for name in comparison_features.MINAKAWA_VARIANTS
        }
        edges = {
            name: np.full(
                (
                    len(node_labels), len(node_labels),
                    len(comparison_features.MINAKAWA_EDGE_FEATURE_ORDER[name]),
                ),
                float(len(calls)),
            )
            for name in comparison_features.MINAKAWA_VARIANTS
        }
        return nodes, edges

    def fake_preprocessors(nodes, edges, *, years):
        del years
        preprocessors = {
            f"fixture_{name}": SimpleNamespace(fingerprint=f"{name}-fingerprint")
            for name in comparison_features.MINAKAWA_VARIANTS
        }
        return nodes, edges, preprocessors

    def fake_gm_panel(**_kwargs):
        return pd.DataFrame({
            "Year": [2017],
            "Source_Index": [0],
            "Destination_Index": [1],
            "period": ["2017"],
            "True_Log": [1.0],
            "Target_Observed": [True],
            "Prev_Target_Observed": [True],
            **{name: [1.0] for name in GM_BASE_COLUMNS},
        })

    monkeypatch.setattr(comparison_features, "build_rf_feature_rows", fake_rf_feature_rows)
    monkeypatch.setattr(
        comparison_features,
        "build_minakawa_year_features",
        fake_minakawa_year_features,
    )
    monkeypatch.setattr(
        comparison_features,
        "fit_minakawa_preprocessors",
        fake_preprocessors,
    )
    monkeypatch.setattr(comparison_features, "build_gm_panel", fake_gm_panel)

    bundle = comparison_features.build_comparison_features(scope)

    assert calls == [None, None, None]
    assert set(bundle.minakawa_nodes) == set(comparison_features.MINAKAWA_VARIANTS)
    assert set(bundle.minakawa_edges) == set(comparison_features.MINAKAWA_VARIANTS)


def _replace_selected_parameters(selected, family, mutate):
    values = dict(selected[family].parameters)
    mutate(values)
    selected[family] = replace(
        selected[family],
        parameters=MappingProxyType(values),
        parameters_hash=sha256_json(values),
    )


@pytest.mark.parametrize(
    "failure",
    (
        "malformed_minakawa_architecture",
        "missing_minakawa_locked_parameter",
        "incompatible_minakawa_feature_dimension",
        "rf_not_1000_trees",
        "nonfinite_rf_target",
        "changed_gm_design_contract",
        "empty_native_inventory",
        "incompatible_epoch_budget",
    ),
)
def test_comparison_incompatibilities_fail_before_output(
    tmp_path: Path, bounded_inputs, failure: str
):
    backend, layout, scope, features, selected = _comparison_backend_fixture(
        tmp_path, bounded_inputs
    )
    if failure == "malformed_minakawa_architecture":
        _replace_selected_parameters(
            selected,
            "minakawa_ggae_gravity",
            lambda values: values.__setitem__("encoder_layers", 3),
        )
    elif failure == "missing_minakawa_locked_parameter":
        _replace_selected_parameters(
            selected,
            "minakawa_mlp_paper",
            lambda values: values.pop("dropout"),
        )
    elif failure == "incompatible_minakawa_feature_dimension":
        nodes = dict(features.minakawa_nodes)
        nodes["mlp_rich"] = nodes["mlp_rich"][..., :-1]
        features = replace(features, minakawa_nodes=nodes)
        backend.prepare = lambda: (scope, features)
    elif failure == "rf_not_1000_trees":
        _replace_selected_parameters(
            selected,
            "random_forest",
            lambda values: values.__setitem__("n_estimators", 999),
        )
    elif failure == "nonfinite_rf_target":
        target = features.rf_y.copy()
        target[0] = np.nan
        features = replace(features, rf_y=target)
        backend.prepare = lambda: (scope, features)
    elif failure == "changed_gm_design_contract":
        features = replace(
            features,
            gm_panel=features.gm_panel.drop(columns=[GM_BASE_COLUMNS[-1]]),
        )
        backend.prepare = lambda: (scope, features)
    elif failure == "empty_native_inventory":
        features = replace(
            features,
            rf_x=np.empty((0, 1), dtype=float),
            rf_y=np.empty(0, dtype=float),
        )
        backend.prepare = lambda: (scope, features)
    else:
        selected["minakawa_mlp_rich"] = replace(
            selected["minakawa_mlp_rich"], epoch_budget=0
        )
    with pytest.raises((ArtifactError, KeyError, ValueError)):
        backend.run(requested_device="cpu")
    assert not layout.weights_root.exists()
    assert not layout.results_root.exists()


def test_valid_comparison_preflight_reaches_output_allocation(
    tmp_path: Path, bounded_inputs, monkeypatch
):
    backend, layout, *_ = _comparison_backend_fixture(tmp_path, bounded_inputs)
    monkeypatch.setattr(
        backend,
        "_train_or_resume",
        lambda **_: (_ for _ in ()).throw(RuntimeError("after output allocation")),
    )
    with pytest.raises(RuntimeError, match="after output allocation"):
        backend.run(requested_device="cpu")
    assert layout.weights_root.is_dir()
    assert layout.results_root.is_dir()
    manifest = __import__("json").loads(layout.run_manifest.read_text())
    assert manifest["comparison_boundary_hash"] == manifest["identity"][
        "comparison_boundary_hash"
    ]
    assert manifest["comparison_boundary_payload"]["rf_estimator_parameters"][
        "n_jobs"
    ] == 1


def test_validate_and_run_bind_same_rf_construction_setting(
    tmp_path: Path, bounded_inputs, monkeypatch
):
    backend, layout, *_ = _comparison_backend_fixture(tmp_path, bounded_inputs)
    validated = backend.validate_only(requested_device="cpu", n_jobs=2)
    monkeypatch.setattr(
        backend,
        "_train_or_resume",
        lambda **_: (_ for _ in ()).throw(RuntimeError("after output allocation")),
    )
    with pytest.raises(RuntimeError, match="after output allocation"):
        backend.run(requested_device="cpu", n_jobs=2)
    manifest = __import__("json").loads(layout.run_manifest.read_text())
    assert validated["comparison_boundary_hash"] == manifest[
        "comparison_boundary_hash"
    ]
    assert validated["comparison_boundary_payload"]["rf_estimator_parameters"][
        "n_jobs"
    ] == 2
