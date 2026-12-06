"""Target-free causal feature construction for frozen model adapters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from Models.fusion_parliament import (
    fusion_reference_and_prob_features,
    rolling_log_reference_from_state,
)
from Scientific_Protocol.artifacts import (
    ArtifactError,
    sha256_array,
    sha256_json,
)
from Scientific_Protocol.features import ScopedFeatureRepository, _finite_fill
from Scientific_Protocol.preprocessing import FittedPreprocessorBundle

from Comparison.features import (
    MINAKAWA_EDGE_FEATURE_ORDER,
    MINAKAWA_NODE_FEATURE_ORDER,
    build_minakawa_year_features,
)


@dataclass(frozen=True)
class FrozenFeatureProvider:
    """Exogenous/preprocessor state only; no target or scoring artifact."""

    calendar: tuple[int, ...]
    node_labels: tuple[str, ...]
    fusion_preprocessors: Mapping[str, FittedPreprocessorBundle]
    minakawa_preprocessors: Mapping[str, FittedPreprocessorBundle]
    tower_b: Mapping[str, np.ndarray]
    tower_c_static: np.ndarray
    tower_c_visa: np.ndarray
    tower_c_stock: np.ndarray
    static_distance: np.ndarray
    feature_state_hash: str

    @classmethod
    def build(
        cls,
        *,
        calendar: Sequence[int],
        node_labels: Sequence[str],
        fusion_preprocessors: Mapping[str, FittedPreprocessorBundle],
        minakawa_preprocessors: Mapping[str, FittedPreprocessorBundle],
    ) -> "FrozenFeatureProvider":
        from Gravity.get import (
            get_dyadic_resistance,
            get_migration_stock_matrix,
        )

        years = tuple(int(value) for value in calendar)
        labels = tuple(str(value) for value in node_labels)
        if not years or years != tuple(range(years[0], years[-1] + 1)):
            raise ArtifactError("Frozen feature calendar must be contiguous.")
        # Invoke the exact Plan-1 node-feature builder without retaining its
        # repository/path owner. It uses only labels and exogenous sources.
        builder = object.__new__(ScopedFeatureRepository)
        builder.labels = labels
        econ, conflict, social = ScopedFeatureRepository._load_node_features(
            builder, years
        )
        branches: dict[str, np.ndarray] = {}
        for name, values, output in (
            ("tower_b_econ", econ, "x_econ"),
            ("tower_b_conf", conflict, "x_conf"),
            ("tower_b_social", social, "x_soc"),
        ):
            preprocessor = fusion_preprocessors[name]
            raw = _finite_fill(values)
            transformed = preprocessor.transform(
                raw.reshape(-1, raw.shape[-1]),
                feature_names=preprocessor.feature_names,
            ).reshape(raw.shape)
            branches[output] = transformed.transpose(1, 0, 2).astype(
                np.float32, copy=False
            )
        resistance_2000 = _finite_fill(
            get_dyadic_resistance(list(labels), 2000)
        )
        resistance_2000[:, :, 0] = np.log1p(
            np.maximum(resistance_2000[:, :, 0], 0.0)
        )
        static_pre = fusion_preprocessors["tower_c_static"]
        static_raw = resistance_2000[:, :, :4]
        static = static_pre.transform(
            static_raw.reshape(-1, static_raw.shape[-1]),
            feature_names=static_pre.feature_names,
        ).reshape(static_raw.shape)
        visas = []
        stocks = []
        for year in years:
            current = _finite_fill(
                get_dyadic_resistance(list(labels), int(year))
            )
            visas.append(current[:, :, 4])
            stocks.append(
                np.log1p(
                    np.maximum(
                        _finite_fill(
                            get_migration_stock_matrix(list(labels), int(year))
                        ),
                        0.0,
                    )
                )
            )
        static_distance = resistance_2000[:, :, 0]
        visa_values = np.stack(visas, axis=0).astype(np.float32)
        stock_values = np.stack(stocks, axis=0).astype(np.float32)
        feature_state_hash = sha256_json(
            {
                "calendar": list(years),
                "node_labels": list(labels),
                "fusion_preprocessors": {
                    name: value.fingerprint
                    for name, value in sorted(fusion_preprocessors.items())
                },
                "minakawa_preprocessors": {
                    name: value.fingerprint
                    for name, value in sorted(minakawa_preprocessors.items())
                },
                "tower_b": {
                    name: sha256_array(value)
                    for name, value in sorted(branches.items())
                },
                "tower_c_static": sha256_array(
                    np.asarray(static, dtype=np.float32)
                ),
                "tower_c_visa": sha256_array(visa_values),
                "tower_c_stock": sha256_array(stock_values),
                "static_distance": sha256_array(
                    np.asarray(static_distance, dtype=np.float64)
                ),
            }
        )
        return cls(
            calendar=years,
            node_labels=labels,
            fusion_preprocessors=dict(fusion_preprocessors),
            minakawa_preprocessors=dict(minakawa_preprocessors),
            tower_b=branches,
            tower_c_static=np.asarray(static, dtype=np.float32),
            tower_c_visa=visa_values,
            tower_c_stock=stock_values,
            static_distance=np.asarray(static_distance, dtype=np.float64),
            feature_state_hash=feature_state_hash,
        )

    def minakawa_features(
        self,
        *,
        variant: str,
        target_index: int,
        state_before: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if target_index <= 0:
            raise ArtifactError("Minakawa prediction requires one lag year.")
        node, edge = build_minakawa_year_features(
            node_labels=self.node_labels,
            feature_year=self.calendar[target_index] - 1,
            lag_state=np.asarray(state_before[target_index - 1]),
        )
        node_values = np.asarray(node[variant], dtype=np.float64)
        edge_values = np.asarray(edge[variant], dtype=np.float64)
        if variant == "mlp_rich":
            node_pre = self.minakawa_preprocessors["minakawa_mlp_rich_node"]
            edge_pre = self.minakawa_preprocessors["minakawa_mlp_rich_edge"]
            node_values = node_pre.transform(
                node_values,
                feature_names=MINAKAWA_NODE_FEATURE_ORDER[variant],
            )
            edge_values = edge_pre.transform(
                edge_values.reshape(-1, edge_values.shape[-1]),
                feature_names=MINAKAWA_EDGE_FEATURE_ORDER[variant],
            ).reshape(edge_values.shape)
        return (
            np.asarray(node_values, dtype=np.float32),
            np.asarray(edge_values, dtype=np.float32),
        )

    def tower_a_snapshot(
        self, *, state_flow: np.ndarray, target_index: int
    ) -> Any:
        from Centralities.core import (
            compute_node_centralities,
            compute_node_centralities_directed,
        )
        from torch_geometric.data import Data

        if target_index <= 0:
            raise ArtifactError("Fusion Tower A requires a previous state row.")
        state = np.asarray(state_flow[target_index - 1], dtype=np.float64)
        binary = (state > 0).astype(np.float64)
        topology = _finite_fill(
            np.hstack(
                [
                    compute_node_centralities(binary, use_weights=False),
                    compute_node_centralities_directed(state, use_weights=True),
                ]
            )
        )
        preprocessor = self.fusion_preprocessors["tower_a_node"]
        nodes = preprocessor.transform(
            topology, feature_names=preprocessor.feature_names
        )
        rows, columns = np.where(binary > 0)
        if len(rows) == 0:
            raise ArtifactError("Fusion Tower-A prediction graph has no edges.")
        flow = np.log1p(np.maximum(state[rows, columns], 0.0))
        distance = self.static_distance[rows, columns]
        flow_scale = float(flow.std()) or 1.0
        distance_scale = float(distance.std()) or 1.0
        edge_attr = np.stack(
            [
                (flow - float(flow.mean())) / flow_scale,
                (distance - float(distance.mean())) / distance_scale,
            ],
            axis=1,
        )
        return Data(
            x=torch.as_tensor(nodes, dtype=torch.float32),
            edge_index=torch.as_tensor(
                np.stack([rows, columns]), dtype=torch.long
            ),
            edge_attr=torch.as_tensor(edge_attr, dtype=torch.float32),
            year=int(self.calendar[target_index - 1]),
        )

    def tower_c_dynamic(self, state_flow: np.ndarray) -> np.ndarray:
        state = np.asarray(state_flow, dtype=np.float64)
        if state.shape[0] != len(self.calendar):
            raise ArtifactError("Fusion state and feature calendar differ.")
        raw = np.stack(
            [
                np.log1p(np.maximum(state, 0.0)),
                self.tower_c_visa,
                self.tower_c_stock,
            ],
            axis=-1,
        ).transpose(1, 2, 0, 3)
        preprocessor = self.fusion_preprocessors["tower_c_dynamic"]
        return preprocessor.transform(
            raw.reshape(-1, raw.shape[-1]),
            feature_names=preprocessor.feature_names,
        ).reshape(raw.shape).astype(np.float32, copy=False)

    def fusion_batch(
        self,
        *,
        model: Any,
        target_index: int,
        source_indices: np.ndarray,
        destination_indices: np.ndarray,
        state_before: np.ndarray,
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], np.ndarray]:
        """Materialize inference inputs for the frozen model's active towers.

        Args:
            model: Frozen full or structurally ablated Fusion model.
            target_index: Position of the prediction year in the causal calendar.
            source_indices: Source node indices [rows], integer.
            destination_indices: Destination node indices [rows], integer.
            state_before: Available flow history [years, nodes, nodes], float64.
            device: Device for all materialized float32 model inputs.

        Returns:
            Active model inputs and their rolling log reference [rows], float32.

        Raises:
            ArtifactError: If the forecast lacks the active model's history depth.
        """
        # 1. Encode Tower A and the rolling reference using cutoff-safe data.
        target = int(target_index)
        sequences = model.tower_sequence_lengths
        if target < max((5, *sequences.values())):
            raise ArtifactError("Fusion prediction lacks selected history depth.")
        snapshot = self.tower_a_snapshot(
            state_flow=state_before, target_index=target,
        ).to(device)
        model.tower_a.eval()
        with torch.no_grad():
            embeddings = model.tower_a(
                snapshot.x, snapshot.edge_index, snapshot.edge_attr,
            )  # [nodes, tower_a_embedding]
        source = np.asarray(source_indices, dtype=np.int64)  # [rows]
        destination = np.asarray(destination_indices, dtype=np.int64)  # [rows]
        reference = rolling_log_reference_from_state(state_before, target)  # [nodes, nodes]
        reference_values = reference[source, destination].astype(np.float32)  # [rows]
        _, probabilities = fusion_reference_and_prob_features(
            model.variant, rolling_reference_log=torch.as_tensor(reference_values),
        )  # [rows, 4]
        values = {
            "z_a_src": embeddings[source],  # [rows, tower_a_embedding]
            "z_a_dst": embeddings[destination],  # [rows, tower_a_embedding]
            "prob_feats": probabilities.to(device),  # [rows, 4]
        }

        # 2. Materialize only B/C windows consumed by the fitted topology.
        if "tower_b" in sequences:
            window = slice(target - int(sequences["tower_b"]), target)
            for side, indices in (("src", source), ("dst", destination)):
                for name, feature in (("be", "x_econ"), ("bc", "x_conf"), ("bs", "x_soc")):
                    values[f"{name}_{side}"] = torch.as_tensor(
                        self.tower_b[feature][indices, window], dtype=torch.float32, device=device,
                    )  # [rows, tower_b_sequence, features]
        if "tower_c" in sequences:
            window = slice(target - int(sequences["tower_c"]), target)
            dynamic = self.tower_c_dynamic(state_before)  # [nodes, nodes, years, features]
            values["c_stat"] = torch.as_tensor(
                self.tower_c_static[source, destination], dtype=torch.float32, device=device,
            )  # [rows, static_features]
            values["c_dyn"] = torch.as_tensor(
                dynamic[source, destination, window], dtype=torch.float32, device=device,
            )  # [rows, tower_c_sequence, dynamic_features]
        return values, reference_values  # [rows] reference values
