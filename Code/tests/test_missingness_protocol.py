from __future__ import annotations

import numpy as np
import pandas as pd

from Metrics.core import (
    calculate_all_results,
    calculate_comparable_mass_results,
    calculate_world_total_results,
)
from Temporal_Evaluation import (
    GraphArtifacts, PredictionBatch, run_sequential, summarize_prediction_ledger,
)
from build_data import build_artifacts


def _write_synthetic_artifacts(tmp_path, start_year=2018, t_steps=6):
    tmp_path.mkdir(parents=True, exist_ok=True)
    years = list(range(start_year, start_year + t_steps))
    nodes = 3
    labels = np.array(["AAA", "BBB", "CCC"])
    inference = np.zeros((nodes, nodes), dtype=bool)
    # AAA/BBB are reporting destinations; every foreign nationality is eligible.
    inference[:, 0] = True
    inference[:, 1] = True
    np.fill_diagonal(inference, False)
    training = np.zeros((nodes, nodes), dtype=bool)
    training[0, 1] = True  # fully observed AAA nationality -> BBB destination

    raw = np.full((t_steps, nodes, nodes), np.nan, dtype=np.float32)
    observed = np.zeros_like(raw, dtype=bool)
    for t in range(t_steps):
        for src, dst in zip(*np.where(inference)):
            raw[t, src, dst] = 10.0 + t + src + dst
            observed[t, src, dst] = True
    # A required nationality-destination target is missing late in the fixture.
    if t_steps > 4:
        raw[4:, 2, 0] = np.nan
        observed[4:, 2, 0] = False

    legacy = np.where(observed, raw, 0.0).astype(np.float32)
    # Existing training-safe adjacency deliberately contains only the old training edge.
    legacy[:, ~training] = 0.0
    world = np.full((t_steps, nodes), np.nan, dtype=np.float32)
    world[:, 0] = 100.0
    world[:, 1] = 120.0
    world_mask = np.isfinite(world)
    expected = inference.copy()
    expected_count = np.broadcast_to(expected.sum(axis=0), (t_steps, nodes)).copy().astype(np.int32)
    observed_expected_count = np.zeros((t_steps, nodes), dtype=np.int32)
    missing_expected_count = np.zeros((t_steps, nodes), dtype=np.int32)
    comparable_truth = np.full((t_steps, nodes), np.nan, dtype=np.float32)
    comparable_available = np.zeros((t_steps, nodes), dtype=bool)
    comparable_source = np.full(
        (t_steps, nodes), "mass_truth_unavailable_no_pretest_reporting", dtype="<U64"
    )
    comparable_mask_type = np.full((t_steps, nodes), "unavailable", dtype="<U40")
    for t in range(t_steps):
        for dst in range(nodes):
            expected_dst = expected[:, dst]
            observed_expected = expected_dst & observed[t, :, dst]
            observed_expected_count[t, dst] = observed_expected.sum()
            missing_expected_count[t, dst] = expected_dst.sum() - observed_expected.sum()
            if expected_dst.any() and missing_expected_count[t, dst] == 0:
                current_observed = inference[:, dst] & observed[t, :, dst]
                comparable_truth[t, dst] = raw[t, current_observed, dst].sum()
                comparable_available[t, dst] = True
                comparable_source[t, dst] = "complete_bilateral_sum"
                comparable_mask_type[t, dst] = "current_year_observed_country_mask"
            elif world_mask[t, dst]:
                comparable_truth[t, dst] = world[t, dst]
                comparable_available[t, dst] = True
                comparable_source[t, dst] = "world_fallback_incomplete_bilateral"
                comparable_mask_type[t, dst] = "inference_edge_mask"
            elif expected_dst.any():
                comparable_source[t, dst] = "mass_truth_unavailable"

    np.save(tmp_path / "bilateral_target_flows.npy", raw)
    np.save(tmp_path / "bilateral_target_observed_mask.npy", observed)
    np.save(tmp_path / "training_edge_mask.npy", training)
    np.save(tmp_path / "inference_edge_mask.npy", inference)
    np.save(tmp_path / "world_inflow_totals.npy", world)
    np.save(tmp_path / "world_inflow_available_mask.npy", world_mask)
    np.save(tmp_path / "expected_bilateral_reporting_mask.npy", expected)
    np.save(tmp_path / "comparable_mass_truth.npy", comparable_truth)
    np.save(tmp_path / "comparable_mass_truth_available_mask.npy", comparable_available)
    np.save(tmp_path / "comparable_mass_truth_source.npy", comparable_source)
    np.save(tmp_path / "comparable_mass_prediction_mask_type.npy", comparable_mask_type)
    np.save(tmp_path / "comparable_mass_expected_corridor_count.npy", expected_count)
    np.save(tmp_path / "comparable_mass_observed_expected_corridor_count.npy", observed_expected_count)
    np.save(tmp_path / "comparable_mass_missing_expected_corridor_count.npy", missing_expected_count)
    np.save(tmp_path / "adj_matrices.npy", legacy)
    np.save(tmp_path / "node_labels.npy", labels)
    (tmp_path / "dataset_metadata.txt").write_text(
        f"START_YEAR={years[0]}\nEND_YEAR={years[-1]}\n"
    )
    return raw, observed, training, inference


def _state_predictor(offset):
    def predict(target_idx, rows, cols, state_before):
        # A deliberately state-dependent target-free predictor.
        pred_flow = state_before[target_idx - 1, rows, cols] + offset
        return PredictionBatch(pred_log=np.log1p(pred_flow))

    return predict


def _nonleaking_state_predictor(seen_current):
    def predict(target_idx, rows, cols, state_before):
        # A bad adapter could read state[t]; this must still not reveal t truth.
        seen_current.append(float(state_before[target_idx, 0, 1]))
        return PredictionBatch(pred_log=np.log1p(state_before[target_idx - 1, rows, cols] + 1.0))
    return predict


def test_missingness_aware_recursive_protocol(tmp_path):
    raw, observed, training, inference = _write_synthetic_artifacts(tmp_path)
    artifacts = GraphArtifacts.load(tmp_path)
    assert np.isnan(artifacts.raw_targets[4, 2, 0])
    assert not artifacts.observed_mask[4, 2, 0]
    assert np.array_equal(artifacts.training_edge_mask, training)
    assert inference[2, 0] and not training[2, 0]  # inference-only corridor

    first_state = artifacts.finite_state_template()
    assert np.isfinite(first_state).all()  # model-forward state is safe

    current_values = []
    run_sequential(artifacts, "NoLeak", _nonleaking_state_predictor(current_values), [4, 5])
    assert current_values[0] == raw[3, 0, 1]  # repeats pretest state, not 2022 truth
    assert current_values[0] != raw[4, 0, 1]

    model_a = run_sequential(artifacts, "Model_A", _state_predictor(5.0), [4, 5])
    model_b = run_sequential(artifacts, "Model_B", _state_predictor(9.0), [4, 5])
    missing_2022 = model_a.ledger.query("Year == 2022 and Source_Index == 2 and Destination_Index == 0").iloc[0]
    missing_2023 = model_a.ledger.query("Year == 2023 and Source_Index == 2 and Destination_Index == 0").iloc[0]
    missing_2023_b = model_b.ledger.query("Year == 2023 and Source_Index == 2 and Destination_Index == 0").iloc[0]

    assert not missing_2022["Target_Observed"]
    assert not missing_2022["Per_Corridor_Eval_Eligible"]
    assert missing_2023["Used_Recursive_Lag"]
    assert missing_2023["Prev_Lag_Source"] == "recursive_model_prediction"
    assert np.isclose(
        missing_2023["Prev_Flow_Used"],
        np.expm1(missing_2022["Pred_Log_Model_A"]),
    )
    assert not np.isclose(missing_2023["Prev_Flow_Used"], missing_2023_b["Prev_Flow_Used"])

    observed_row = model_a.ledger.query("Year == 2022 and Source_Index == 0 and Destination_Index == 1").iloc[0]
    assert observed_row["Target_Observed"]
    assert observed_row["Per_Corridor_Eval_Eligible"]
    assert observed_row["World_Mass_Eval_Eligible"]

    bilateral = calculate_all_results(model_a.ledger, ["Model_A"], include_corridor_metrics=False)
    assert set(bilateral["diagnostics"]["Corridor"]) == {"0_1"}
    for evaluation_set in bilateral["sets"].values():
        assert set(evaluation_set["Corridor"]) <= {"0_1"}
    world = calculate_world_total_results(model_a.ledger, ["Model_A"])
    protocol_audit = summarize_prediction_ledger(model_a.ledger, "Model_A")
    assert protocol_audit.loc[protocol_audit["Year"] == 2023, "Recursive_Lag_Count"].item() > 0
    destination = world["destination_year"]
    assert destination.groupby(["Model", "Year", "Destination"]).size().max() == 1
    assert (destination["Predictions_Included"] == 2).all()  # self nationality excluded
    assert (destination["True_World_Inflow"] != destination["Predicted_Total_Inflow"]).any()
    yearly = world["metrics"].query("Metric_Level == 'GlobalYear'")
    assert set(yearly["Year"].astype(int)) == {2022, 2023}
    assert (yearly["True_Global_Inflow"] == 220.0).all()  # World rows, not bilateral sums
    comparable = calculate_comparable_mass_results(model_a.ledger, ["Model_A"])
    assert {"complete_bilateral_sum", "world_fallback_incomplete_bilateral", "Hybrid_Comparable_Mass"} <= set(
        comparable["metrics"]["Truth_Source"]
    )
    assert not comparable["destination_year"].empty
    assert not np.any(np.isfinite(raw[4:, 2, 0]))  # truth was never filled during recursion


def test_b11_preprocessor_keeps_missing_truth_and_world_totals(tmp_path):
    rows = []
    for year in range(1995, 2024):
        for destination, nationality, value in (
            ("USA", "FRA", 10.0),
            ("USA", "DEU", 5.0),
            ("DEU", "FRA", 9.0),
            ("DEU", "USA", 4.0),
        ):
            if (year in {2022, 2023}) and (destination, nationality) == ("USA", "FRA"):
                continue
            rows.append({
                "REF_AREA": destination, "CITIZENSHIP": nationality,
                "MEASURE": "B11", "UNIT_MEASURE": "PS", "UNIT_MULT": 0,
                "TIME_PERIOD": year, "OBS_VALUE": value,
            })
        rows.extend([
            {
                "REF_AREA": "USA", "CITIZENSHIP": "W", "MEASURE": "B11",
                "UNIT_MEASURE": "PS", "UNIT_MULT": 0, "TIME_PERIOD": year, "OBS_VALUE": 100.0,
            },
            {
                "REF_AREA": "DEU", "CITIZENSHIP": "W", "MEASURE": "B11",
                "UNIT_MEASURE": "PS", "UNIT_MULT": 0, "TIME_PERIOD": year, "OBS_VALUE": 110.0,
            },
        ])
    raw_path = tmp_path / "oecd_b11.csv"
    graph_dir = tmp_path / "Graph_data"
    pd.DataFrame(rows).to_csv(raw_path, index=False)

    result = build_artifacts(raw_path, graph_dir)
    labels = {label: i for i, label in enumerate(result["node_labels"])}
    t_2022 = result["years"].index(2022)
    fra_to_usa = (labels["FRA"], labels["USA"])
    usa_to_usa = (labels["USA"], labels["USA"])
    assert np.isnan(result["bilateral_target_flows"][(t_2022, *fra_to_usa)])
    assert not result["observed_mask"][(t_2022, *fra_to_usa)]
    assert not result["inference_edge_mask"][usa_to_usa]
    assert result["world_totals"][t_2022, labels["USA"]] == 100.0
    coverage = result["coverage"]
    assert {
        "year", "destination", "expected_corridor_count", "observed_expected_corridor_count",
        "missing_expected_corridor_count", "complete_expected_reporting", "observed_expected_sum",
        "world_total", "world_total_available", "mass_truth", "mass_truth_source",
        "prediction_mask_type", "excluded_aggregate_codes_present", "status", "notes",
    } <= set(coverage.columns)
    usa_2022 = coverage.query("year == 2022 and destination == 'USA'").iloc[0]
    assert usa_2022["status"] == "world_fallback_incomplete_bilateral"
    assert usa_2022["world_total"] == 100.0
    assert usa_2022["observed_bilateral_sum"] != usa_2022["world_total"]


def test_aggregate_filter_and_hybrid_comparable_mass_protocol(tmp_path):
    rows = []
    for year in range(1995, 2024):
        for destination, nationality, value in (
            ("USA", "FRA", 10.0),
            ("USA", "DEU", 20.0),
            ("DEU", "FRA", 30.0),
            ("DEU", "USA", 40.0),
        ):
            if (year, destination, nationality) in {(2020, "USA", "FRA"), (2021, "DEU", "USA")}:
                continue
            rows.append({
                "REF_AREA": destination, "CITIZENSHIP": nationality, "MEASURE": "B11",
                "UNIT_MEASURE": "PS", "UNIT_MULT": 0, "TIME_PERIOD": year, "OBS_VALUE": value,
            })
        if year == 2019:  # A legitimate but post-test-start inference-only nationality.
            rows.append({
                "REF_AREA": "USA", "CITIZENSHIP": "ITA", "MEASURE": "B11",
                "UNIT_MEASURE": "PS", "UNIT_MULT": 0, "TIME_PERIOD": year, "OBS_VALUE": 7.0,
            })
            rows.extend([
                {
                    "REF_AREA": "CRI", "CITIZENSHIP": "FRA", "MEASURE": "B11",
                    "UNIT_MEASURE": "PS", "UNIT_MULT": 0, "TIME_PERIOD": year, "OBS_VALUE": 11.0,
                },
                {
                    "REF_AREA": "CRI", "CITIZENSHIP": "W", "MEASURE": "B11",
                    "UNIT_MEASURE": "PS", "UNIT_MULT": 0, "TIME_PERIOD": year, "OBS_VALUE": 50.0,
                },
            ])
        for aggregate_code in ("W_X", "EU15", "UNK"):
            rows.append({
                "REF_AREA": "USA", "CITIZENSHIP": aggregate_code, "MEASURE": "B11",
                "UNIT_MEASURE": "PS", "UNIT_MULT": 0, "TIME_PERIOD": year, "OBS_VALUE": 1.0,
            })
        if not (year == 2021):
            rows.append({
                "REF_AREA": "DEU", "CITIZENSHIP": "W", "MEASURE": "B11",
                "UNIT_MEASURE": "PS", "UNIT_MULT": 0, "TIME_PERIOD": year, "OBS_VALUE": 100.0,
            })
        rows.append({
            "REF_AREA": "USA", "CITIZENSHIP": "W", "MEASURE": "B11",
            "UNIT_MEASURE": "PS", "UNIT_MULT": 0, "TIME_PERIOD": year, "OBS_VALUE": 90.0,
        })
    raw_path = tmp_path / "hybrid_b11.csv"
    graph_dir = tmp_path / "hybrid_graph"
    pd.DataFrame(rows).to_csv(raw_path, index=False)
    result = build_artifacts(raw_path, graph_dir)
    labels = {label: index for index, label in enumerate(result["node_labels"])}
    assert not {"W", "W_X", "EU15", "UNK"} & set(labels)
    assert set(result["node_labels"]).isdisjoint({"W", "W_X", "EU15", "UNK"})
    usa, deu, ita, cri = labels["USA"], labels["DEU"], labels["ITA"], labels["CRI"]
    expected = result["expected_bilateral_reporting_mask"]
    assert result["inference_edge_mask"][ita, usa]
    assert not expected[ita, usa]  # no 1995-2018 observation may enter expected reporting.

    coverage = result["coverage"]
    usa_2019 = coverage.query("year == 2019 and destination == 'USA'").iloc[0]
    usa_2020 = coverage.query("year == 2020 and destination == 'USA'").iloc[0]
    deu_2021 = coverage.query("year == 2021 and destination == 'DEU'").iloc[0]
    cri_2019 = coverage.query("year == 2019 and destination == 'CRI'").iloc[0]
    assert usa_2019["mass_truth_source"] == "complete_bilateral_sum"
    assert usa_2019["missing_expected_corridor_count"] == 0
    assert usa_2020["mass_truth_source"] == "world_fallback_incomplete_bilateral"
    assert usa_2020["missing_expected_corridor_count"] == 1
    assert deu_2021["mass_truth_source"] == "mass_truth_unavailable"
    assert not deu_2021["mass_truth_available"]
    assert cri_2019["expected_corridor_count"] == 0
    assert cri_2019["world_total_available"]
    assert cri_2019["mass_truth_source"] == "mass_truth_unavailable_no_pretest_reporting"
    assert not cri_2019["mass_truth_available"]
    assert "World metadata exists" in cri_2019["notes"]
    assert result["inference_edge_mask"][:, cri].any()  # Costa Rica remains an inference destination.
    aggregate_audit = result["aggregate_audit"]
    assert {
        "raw_code", "dimension", "row_count", "years", "destinations", "exclusion_reason",
        "used_as_graph_node", "used_as_world_metadata",
    } == set(aggregate_audit.columns)
    assert {"W", "W_X", "EU15", "UNK"} <= set(aggregate_audit["raw_code"])
    assert not aggregate_audit["used_as_graph_node"].any()
    assert aggregate_audit.query("raw_code == 'W'")["used_as_world_metadata"].all()
    assert not aggregate_audit.query("raw_code != 'W'")["used_as_world_metadata"].any()

    artifacts = GraphArtifacts.load(graph_dir)

    def predictor(target_idx, source, destination, _state):
        flow = (source + 1) * 10.0 + (destination + 1) + target_idx
        return PredictionBatch(pred_log=np.log1p(flow))

    target_indices = [artifacts.year_index(year) for year in (2019, 2020, 2021)]
    run = run_sequential(artifacts, "Model_A", predictor, target_indices)
    ledger = run.ledger.copy()
    ledger["Pred_Log_Model_B"] = ledger["Pred_Log_Model_A"] + 0.1
    ledger["Pred_Flow_Model_B"] = np.maximum(np.expm1(ledger["Pred_Log_Model_B"]), 0.0)
    comparable = calculate_comparable_mass_results(ledger, ["Model_A", "Model_B"])
    diagnostics = comparable["destination_year"]
    usa_complete = diagnostics.query("Model == 'Model_A' and Year == 2019 and Destination == 'USA'").iloc[0]
    usa_fallback = diagnostics.query("Model == 'Model_A' and Year == 2020 and Destination == 'USA'").iloc[0]
    usa_2019_idx = artifacts.year_index(2019)
    usa_current_observed = (
        artifacts.observed_mask[usa_2019_idx, :, usa] & artifacts.inference_edge_mask[:, usa]
    )
    assert usa_complete["Mass_Prediction_Mask_Type"] == "current_year_observed_country_mask"
    assert usa_complete["Predictions_Included"] == int(usa_current_observed.sum())
    assert usa_complete["Predictions_Included"] > int(expected[:, usa].sum())
    assert usa_complete["Mass_Truth"] == float(
        artifacts.raw_targets[usa_2019_idx, usa_current_observed, usa].sum()
    )
    usa_ledger = ledger.loc[
        (ledger["Year"] == 2019)
        & (ledger["Destination"] == "USA")
        & ledger["Mass_Prediction_Eligible"].astype(bool)
    ]
    assert usa_ledger["Current_Year_Observed_Country"].all()
    assert len(usa_ledger) == int(usa_current_observed.sum())
    assert usa_complete["Predicted_Comparable_Mass"] == float(
        usa_ledger["Pred_Flow_Model_A"].sum()
    )
    assert usa_fallback["Predictions_Included"] == int(artifacts.inference_edge_mask[:, usa].sum())
    assert usa_fallback["Mass_Prediction_Mask_Type"] == "inference_edge_mask"
    assert diagnostics.query("Year == 2019 and Destination == 'CRI'").empty
    assert diagnostics.query("Year == 2021 and Destination == 'DEU'").empty
    assert {"complete_bilateral_sum", "world_fallback_incomplete_bilateral", "Hybrid_Comparable_Mass"} <= set(
        comparable["metrics"]["Truth_Source"]
    )
    static = ["Year", "Destination", "Mass_Truth", "Mass_Truth_Source", "Mass_Prediction_Mask_Type"]
    left = diagnostics.query("Model == 'Model_A'")[static].sort_values(static[:2]).reset_index(drop=True)
    right = diagnostics.query("Model == 'Model_B'")[static].sort_values(static[:2]).reset_index(drop=True)
    assert left.equals(right)
    assert set(comparable["global_by_year"]["Truth_Source"]) == {
        "complete_bilateral_sum", "world_fallback_incomplete_bilateral", "Hybrid_Comparable_Mass",
    }
