"""
Ablation models used for paper-faithful comparisons against the fusion model.

The first implementation targets Caballero Reina et al. (2024). Their gravity
models are log-linear OLS specifications adapted here to OECD B.1
nationality-destination inflows. This module builds those features from raw
gravity files rather than from the scaled tower tensors used by Fusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GCNConv

from Gravity.get import (
    get_conflict_data,
    get_dyadic_resistance,
    get_gravity_data,
    get_migration_stock_matrix,
    get_node_culture,
)
from project_paths import GRAPH_DATA_DIR
from Temporal_Evaluation import GraphArtifacts, PredictionBatch, SequentialRun, run_sequential


EPS = 1e-9


def _pairs_to_mask(template: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Create one aligned boolean pair mask without changing topology masks."""
    mask = np.zeros_like(template, dtype=bool)
    mask[np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)] = True
    return mask


@dataclass(frozen=True)
class CaballeroReinaSpec:
    """Feature switches for Caballero Reina et al. gravity specifications."""

    name: str
    include_contiguity: bool = False
    include_common_language: bool = False
    include_unemployment: bool = False
    include_lagged_flow: bool = False
    include_migrant_stock: bool = False
    include_period_fixed_effects: bool = True
    feature_lag: int = 1


CABALLERO_REINA_GM_SMALL = CaballeroReinaSpec(
    name="Caballero_Reina_GM_SMALL",
)

CABALLERO_REINA_GM_AVAILABLE_NO_LAG = CaballeroReinaSpec(
    name="Caballero_Reina_GM_AVAILABLE_NoLag",
    include_contiguity=True,
    include_common_language=True,
    include_unemployment=True,
    include_migrant_stock=True,
)

CABALLERO_REINA_GM_AVAILABLE_LARGE = CaballeroReinaSpec(
    name="Caballero_Reina_GM_LARGE_Available",
    include_contiguity=True,
    include_common_language=True,
    include_unemployment=True,
    include_lagged_flow=True,
    include_migrant_stock=True,
)


@dataclass(frozen=True)
class MinakawaGGAESpec:
    """Configuration for Minakawa et al. (2022) GGAE ablations."""

    name: str
    encoder_layers: int = 2
    decoder: str = "gravity"
    feature_mode: str = "paper"
    embedding_dim: int = 1
    mlp_hidden_dim: int = 32
    feature_lag: int = 1
    lr: float = 0.01
    weight_decay: float = 0.0
    dropout: float = 0.0
    epochs: int = 1000
    seed: int = 42


MINAKAWA_GGAE_GCN2 = MinakawaGGAESpec(
    name="Minakawa_GGAE_GCN2",
    encoder_layers=2,
    decoder="gravity",
    feature_mode="paper",
    embedding_dim=1,
)

MINAKAWA_GGAE_GCN2_MLP = MinakawaGGAESpec(
    name="Minakawa_GGAE_GCN2_MLP",
    encoder_layers=2,
    decoder="mlp",
    feature_mode="paper",
    embedding_dim=1,
    mlp_hidden_dim=32,
)

MINAKAWA_GGAE_GCN2_MLP_RICH = MinakawaGGAESpec(
    name="Minakawa_GGAE_GCN2_MLP_Rich",
    encoder_layers=2,
    decoder="mlp",
    feature_mode="migration_rich",
    embedding_dim=16,
    mlp_hidden_dim=64,
)

MINAKAWA_DEFAULT_SPECS = (
    MINAKAWA_GGAE_GCN2,
    MINAKAWA_GGAE_GCN2_MLP,
    MINAKAWA_GGAE_GCN2_MLP_RICH,
)


class _MinakawaTorchGGAE(nn.Module):
    """Torch Geometric implementation of the Minakawa GGAE encoder/decoder."""

    def __init__(self, node_dim: int, edge_dim: int, spec: MinakawaGGAESpec):
        super().__init__()
        self.spec = spec
        self.encoder_layers = nn.ModuleList()
        self.dropout = nn.Dropout(spec.dropout)

        if spec.encoder_layers > 0:
            in_dim = node_dim
            for _ in range(spec.encoder_layers):
                self.encoder_layers.append(GCNConv(in_dim, spec.embedding_dim))
                in_dim = spec.embedding_dim
            self.embedding_dim = spec.embedding_dim
        else:
            self.embedding_dim = node_dim

        if spec.decoder == "gravity":
            self.gravity_head = nn.Linear(self.embedding_dim, 1)
            self.decoder_net = None
        elif spec.decoder == "mlp":
            self.gravity_head = None
            self.decoder_net = nn.Sequential(
                nn.Linear((2 * self.embedding_dim) + edge_dim, spec.mlp_hidden_dim),
                nn.ReLU(),
                nn.Dropout(spec.dropout),
                nn.Linear(spec.mlp_hidden_dim, spec.mlp_hidden_dim),
                nn.ReLU(),
                nn.Dropout(spec.dropout),
                nn.Linear(spec.mlp_hidden_dim, 1),
            )
        else:
            raise ValueError(f"Unknown Minakawa decoder: {spec.decoder}")

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = x
        for conv in self.encoder_layers:
            h = F.relu(conv(h, edge_index))
            h = self.dropout(h)
        return h

    def decode(
        self,
        z: torch.Tensor,
        pair_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = pair_index
        z_src = z[src]
        z_dst = z[dst]

        if self.spec.decoder == "gravity":
            if edge_attr.shape[1] < self.embedding_dim:
                pad = self.embedding_dim - edge_attr.shape[1]
                edge_attr = F.pad(edge_attr, (0, pad))
            h_edge = z_src + z_dst - edge_attr[:, : self.embedding_dim]
            return self.gravity_head(h_edge).squeeze(-1)

        dec_in = torch.cat([z_src, z_dst, edge_attr], dim=-1)
        return self.decoder_net(dec_in).squeeze(-1)


class MinakawaGGAEModel:
    """
    Gravity-informed Graph Auto-encoder from Minakawa et al. (2022).

    Paper-faithful core:
        encoder: Identity, 1-layer GCN, or 2-layer GCN
        gravity decoder: W * (H_u + H_v - E_uv) + B in log space
        surrogate decoder: 3-layer MLP([H_u || H_v || E_uv])
        optimizer/loss: Adam, lr=0.01, MSE on log edge weights

    Migration adaptation:
        the paper's GDP node mass is represented as
        log(GDP_per_capita) + log(Population), and distance is log(distance).
        The rich surrogate variant adds available feature-factory node and edge
        covariates because the surrogate decoder is explicitly proposed for
        multi-dimensional node/edge features.
    """

    NODE_FEATURES = [
        "GDP_per_capita",
        "Population",
        "Inflation",
        "Unemployment",
        "FDI_Inflows",
        "Trade_Perc_GDP",
        "Urban_Pop_Perc",
        "Fem_Labor_Part",
        "Under5_Mortality_Rate",
        "Life_Expectancy_WDI",
    ]
    CONFLICT_FEATURES = ["conflict_deaths_log", "is_conflict", "is_war"]
    CULTURE_COLUMNS = [
        "pct_christian",
        "pct_judaism",
        "pct_muslim",
        "pct_hindu",
        "pct_buddhist",
        "pct_nonrelig",
    ]

    def __init__(
        self,
        spec: MinakawaGGAESpec = MINAKAWA_GGAE_GCN2,
        graph_data_dir: Path = GRAPH_DATA_DIR,
        device: torch.device | str | None = None,
        clip_log_min: float = 0.0,
        clip_log_max: float = 25.0,
    ):
        self.spec = spec
        self.name = spec.name
        self.graph_data_dir = Path(graph_data_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.clip_log_min = clip_log_min
        self.clip_log_max = clip_log_max

        self.model_: _MinakawaTorchGGAE | None = None
        self.node_scaler_: StandardScaler | None = None
        self.edge_scaler_: StandardScaler | None = None
        self.training_summary_: dict[str, object] = {}

        self.node_labels_: np.ndarray | None = None
        self.adj_matrices_: np.ndarray | None = None
        self.bin_matrices_: np.ndarray | None = None
        self.valid_mask_: np.ndarray | None = None
        self.inference_mask_: np.ndarray | None = None
        self.raw_targets_: np.ndarray | None = None
        self.observed_mask_: np.ndarray | None = None
        self.artifacts_: GraphArtifacts | None = None
        self.years_: list[int] | None = None
        self.year_to_idx_: dict[int, int] | None = None

    def fit(self, train_end_year: int, start_year: int | None = None):
        self._load_graph()
        assert self.years_ is not None

        earliest_safe_year = self.years_[0] + self.spec.feature_lag
        train_years = [y for y in self.years_ if earliest_safe_year <= y <= train_end_year]
        if start_year is not None:
            train_years = [y for y in train_years if y >= start_year]
        if not train_years:
            raise ValueError("No training years selected for Minakawa GGAE.")

        self._fit_feature_scalers(train_years)
        train_batches = [self._build_torch_batch(y, training=True) for y in train_years]
        node_dim = train_batches[0]["x"].shape[1]
        edge_dim = train_batches[0]["edge_attr"].shape[1]

        torch.manual_seed(self.spec.seed)
        np.random.seed(self.spec.seed)
        self.model_ = _MinakawaTorchGGAE(node_dim, edge_dim, self.spec).to(self.device)
        optimizer = torch.optim.Adam(
            self.model_.parameters(),
            lr=self.spec.lr,
            weight_decay=self.spec.weight_decay,
        )

        self.model_.train()
        final_loss = np.nan
        for _ in range(self.spec.epochs):
            optimizer.zero_grad()
            losses = []
            for batch in train_batches:
                z = self.model_.encode(batch["x"], batch["graph_edge_index"])
                pred = self.model_.decode(z, batch["pair_index"], batch["edge_attr"])
                losses.append(F.mse_loss(pred, batch["target"]))
            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach().cpu())

        self.training_summary_ = {
            "model": self.name,
            "paper": "Minakawa et al. 2022 Bilateral Trade Flow Prediction by Gravity-informed Graph Auto-encoder",
            "encoder": "Identity" if self.spec.encoder_layers == 0 else f"GCN({self.spec.encoder_layers})",
            "decoder": (
                "W*(H_u+H_v-E_uv)+B"
                if self.spec.decoder == "gravity"
                else "3-layer MLP([H_u||H_v||E_uv])"
            ),
            "feature_mode": self.spec.feature_mode,
            "feature_lag": int(self.spec.feature_lag),
            "target_scale": "log1p(flow)",
            "loss": "MSE",
            "optimizer": "Adam",
            "learning_rate": float(self.spec.lr),
            "weight_decay": float(self.spec.weight_decay),
            "dropout": float(self.spec.dropout),
            "epochs": int(self.spec.epochs),
            "train_start_year": min(train_years),
            "train_end_year": max(train_years),
            "n_train_years": len(train_years),
            "n_train_edges_per_year": int(self._training_rows_cols()[0].shape[0]),
            "node_dim": int(node_dim),
            "edge_dim": int(edge_dim),
            "embedding_dim": int(self.model_.embedding_dim),
            "final_mse": final_loss,
            "paper_core_node_feature": "log(GDP_per_capita)+log(Population)",
            "paper_core_edge_feature": "log(distance)",
        }
        return self

    def fit_predict_matrix(
        self,
        train_end_year: int,
        predict_years: list[int],
        start_year: int | None = None,
    ) -> np.ndarray:
        return self.fit_predict_run(
            train_end_year=train_end_year,
            predict_years=predict_years,
            start_year=start_year,
        ).prediction_log

    def fit_predict_run(
        self,
        train_end_year: int,
        predict_years: list[int],
        start_year: int | None = None,
    ) -> SequentialRun:
        """Fit on observed training cells, then forecast all inference cells chronologically."""
        self.fit(train_end_year=train_end_year, start_year=start_year)
        assert self.year_to_idx_ is not None
        target_indices = [self.year_to_idx_[year] for year in predict_years]
        artifacts = self._artifacts()

        def predictor(target_idx, rows, cols, state_before):
            return PredictionBatch(
                pred_log=self.predict_for_state(target_idx, rows, cols, state_before)
            )

        return run_sequential(artifacts, self.name, predictor, target_indices)

    def predict_matrix(self, years: list[int]) -> np.ndarray:
        """Backward-compatible matrix wrapper around the sequential protocol."""
        if self.model_ is None:
            raise RuntimeError("Model must be fit before prediction.")
        assert self.year_to_idx_ is not None
        artifacts = self._artifacts()
        target_indices = [self.year_to_idx_[year] for year in years]

        def predictor(target_idx, rows, cols, state_before):
            return PredictionBatch(
                pred_log=self.predict_for_state(target_idx, rows, cols, state_before)
            )

        return run_sequential(artifacts, self.name, predictor, target_indices).prediction_log

    def predict_for_state(
        self,
        target_idx: int,
        rows: np.ndarray,
        cols: np.ndarray,
        state_flow: np.ndarray,
    ) -> np.ndarray:
        """Target-free one-step inference using this model's private finite state."""
        if self.model_ is None:
            raise RuntimeError("Model must be fit before prediction.")
        self._load_graph()
        assert self.year_to_idx_ is not None
        assert self.years_ is not None
        if target_idx < 0 or target_idx >= len(self.years_):
            raise ValueError(f"Target index {target_idx} is outside graph range.")
        if state_flow.shape != self._artifacts().shape or not np.all(np.isfinite(state_flow)):
            raise AssertionError("GGAE inference requires an aligned finite model state.")
        self.model_.eval()
        with torch.no_grad():
            batch = self._build_torch_batch(
                self.years_[target_idx],
                pair_rows=rows,
                pair_cols=cols,
                state_flow=state_flow,
                training=False,
            )
            z = self.model_.encode(batch["x"], batch["graph_edge_index"])
            pred_log = self.model_.decode(z, batch["pair_index"], batch["edge_attr"])
            pred_log_np = pred_log.detach().cpu().numpy()
        pred_log_np = np.nan_to_num(pred_log_np, nan=0.0, posinf=self.clip_log_max, neginf=0.0)
        return np.clip(pred_log_np, self.clip_log_min, self.clip_log_max).astype(np.float64)

    def _load_graph(self):
        if self.adj_matrices_ is not None:
            return

        artifacts = self._artifacts()
        self.node_labels_ = artifacts.node_labels
        # Kept only as a finite legacy-compatible state for old helper calls;
        # never read as bilateral truth or a test target.
        self.adj_matrices_ = artifacts.finite_state_template()
        self.bin_matrices_ = (self.adj_matrices_ > 0).astype(np.float32)
        self.valid_mask_ = artifacts.training_edge_mask
        self.inference_mask_ = artifacts.inference_edge_mask
        self.raw_targets_ = artifacts.raw_targets
        self.observed_mask_ = artifacts.observed_mask
        self.years_ = list(artifacts.years)
        self.year_to_idx_ = {year: idx for idx, year in enumerate(self.years_)}

    def _artifacts(self) -> GraphArtifacts:
        if self.artifacts_ is None:
            self.artifacts_ = GraphArtifacts.load(self.graph_data_dir)
        return self.artifacts_

    def _fit_feature_scalers(self, train_years: list[int]):
        if self.spec.feature_mode != "migration_rich":
            return

        node_frames = []
        edge_frames = []
        for target_year in train_years:
            feature_year = target_year - self.spec.feature_lag
            node_frames.append(self._node_features_raw(feature_year))
            edge_frames.append(self._edge_features_raw(feature_year, pair_mask=self.valid_mask_))

        self.node_scaler_ = StandardScaler()
        self.edge_scaler_ = StandardScaler()
        self.node_scaler_.fit(np.vstack(node_frames))
        self.edge_scaler_.fit(np.vstack(edge_frames))

    def _build_torch_batch(
        self,
        target_year: int,
        *,
        pair_rows: np.ndarray | None = None,
        pair_cols: np.ndarray | None = None,
        state_flow: np.ndarray | None = None,
        training: bool,
    ) -> dict[str, torch.Tensor]:
        self._load_graph()
        assert self.adj_matrices_ is not None
        assert self.year_to_idx_ is not None

        feature_year = target_year - self.spec.feature_lag
        target_idx = self.year_to_idx_[target_year]
        artifacts = self._artifacts()
        if pair_rows is None or pair_cols is None:
            rows, cols = self._training_rows_cols()
        else:
            rows, cols = np.asarray(pair_rows, dtype=int), np.asarray(pair_cols, dtype=int)
        if training:
            eligible = artifacts.training_edge_mask[rows, cols] & artifacts.observed_mask[target_idx, rows, cols]
            if self.spec.feature_mode == "migration_rich":
                eligible &= artifacts.observed_mask[target_idx - 1, rows, cols]
            rows, cols = rows[eligible], cols[eligible]
            if len(rows) == 0:
                raise ValueError(f"No observed GGAE targets remain for {target_year}.")
        pair_mask = np.zeros_like(artifacts.training_edge_mask, dtype=bool)
        pair_mask[rows, cols] = True
        finite_state = artifacts.finite_state_template() if state_flow is None else state_flow
        if finite_state.shape != artifacts.shape or not np.all(np.isfinite(finite_state)):
            raise AssertionError("GGAE batch received an invalid model state.")

        x = self._node_features(feature_year)
        edge_attr = self._edge_features(feature_year, pair_mask=pair_mask, state_flow=finite_state)
        graph_edge_index = self._graph_edge_index(feature_year, finite_state)
        target = (
            np.log1p(artifacts.raw_targets[target_idx, rows, cols]).astype(np.float32)
            if training else np.zeros(len(rows), dtype=np.float32)
        )
        if training and not np.all(np.isfinite(target)):
            raise AssertionError("GGAE loss received a missing bilateral target.")
        pair_index = np.stack([rows, cols], axis=0)

        return {
            "x": torch.tensor(x, dtype=torch.float32, device=self.device),
            "graph_edge_index": torch.tensor(graph_edge_index, dtype=torch.long, device=self.device),
            "pair_index": torch.tensor(pair_index, dtype=torch.long, device=self.device),
            "edge_attr": torch.tensor(edge_attr, dtype=torch.float32, device=self.device),
            "target": torch.tensor(target, dtype=torch.float32, device=self.device),
        }

    def _node_features(self, year: int) -> np.ndarray:
        raw = self._node_features_raw(year)
        if self.spec.feature_mode == "migration_rich" and self.node_scaler_ is not None:
            raw = self.node_scaler_.transform(raw)
        return raw.astype(np.float32)

    def _edge_features(self, year: int, *, pair_mask: np.ndarray, state_flow: np.ndarray) -> np.ndarray:
        raw = self._edge_features_raw(year, pair_mask=pair_mask, state_flow=state_flow)
        if self.spec.feature_mode == "migration_rich" and self.edge_scaler_ is not None:
            raw = self.edge_scaler_.transform(raw)
        return raw.astype(np.float32)

    def _node_features_raw(self, year: int) -> np.ndarray:
        assert self.node_labels_ is not None
        df = get_gravity_data(countries=self.node_labels_, year=year, features=self.NODE_FEATURES)
        if df is None or len(df) == 0:
            df = pd.DataFrame({"iso3": self.node_labels_})
        df = df.set_index("iso3").reindex(self.node_labels_)

        for col in self.NODE_FEATURES:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")
            finite = df[col].replace([np.inf, -np.inf], np.nan).dropna()
            fill_value = finite.median() if len(finite) else 0.0
            df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(fill_value)

        log_gdp_pc = self._log_positive(df["GDP_per_capita"].to_numpy())
        log_pop = self._log_positive(df["Population"].to_numpy())
        log_mass = log_gdp_pc + log_pop
        if self.spec.feature_mode == "paper":
            return log_mass[:, None].astype(np.float32)

        values = [
            log_mass,
            log_gdp_pc,
            log_pop,
            df["Inflation"].to_numpy(dtype=np.float64),
            df["Unemployment"].to_numpy(dtype=np.float64),
            self._signed_log1p(df["FDI_Inflows"].to_numpy(dtype=np.float64)),
            self._signed_log1p(df["Trade_Perc_GDP"].to_numpy(dtype=np.float64)),
            df["Urban_Pop_Perc"].to_numpy(dtype=np.float64),
            df["Fem_Labor_Part"].to_numpy(dtype=np.float64),
            self._signed_log1p(df["Under5_Mortality_Rate"].to_numpy(dtype=np.float64)),
            df["Life_Expectancy_WDI"].to_numpy(dtype=np.float64),
        ]

        conflict = get_conflict_data()
        if conflict is not None and len(conflict):
            conf_y = conflict[conflict["year"] == year].set_index("iso3").reindex(self.node_labels_)
        else:
            conf_y = pd.DataFrame(index=self.node_labels_)
        for col in self.CONFLICT_FEATURES:
            if col not in conf_y.columns:
                conf_y[col] = 0.0
            values.append(pd.to_numeric(conf_y[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))

        culture = get_node_culture(self.node_labels_, year)
        values.extend([culture[:, i].astype(np.float64) for i in range(culture.shape[1])])

        out = np.stack(values, axis=1)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out.astype(np.float32)

    def _edge_features_raw(
        self,
        year: int,
        *,
        pair_mask: np.ndarray | None = None,
        state_flow: np.ndarray | None = None,
    ) -> np.ndarray:
        assert self.node_labels_ is not None
        assert self.adj_matrices_ is not None
        assert self.year_to_idx_ is not None
        rows, cols = np.where(self.valid_mask_ if pair_mask is None else pair_mask)
        resistance = get_dyadic_resistance(self.node_labels_, year)
        log_distance = self._log_positive(resistance[rows, cols, 0])

        if self.spec.feature_mode == "paper":
            return log_distance[:, None].astype(np.float32)

        feature_idx = self.year_to_idx_[year]
        stock = get_migration_stock_matrix(self.node_labels_, year)
        finite_state = self.adj_matrices_ if state_flow is None else state_flow
        lagged_log_flow = np.log1p(np.maximum(finite_state[feature_idx, rows, cols], 0.0))
        values = [
            log_distance,
            resistance[rows, cols, 1].astype(np.float64),
            resistance[rows, cols, 2].astype(np.float64),
            resistance[rows, cols, 3].astype(np.float64),
            resistance[rows, cols, 4].astype(np.float64),
            np.log1p(np.maximum(stock[rows, cols], 0.0)),
            lagged_log_flow.astype(np.float64),
        ]
        out = np.stack(values, axis=1)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out.astype(np.float32)

    def _graph_edge_index(self, feature_year: int, state_flow: np.ndarray) -> np.ndarray:
        assert self.inference_mask_ is not None
        assert self.year_to_idx_ is not None
        if feature_year not in self.year_to_idx_:
            raise ValueError(f"Feature year {feature_year} is outside graph range.")
        feature_idx = self.year_to_idx_[feature_year]
        graph_mask = (state_flow[feature_idx] > 0) & self.inference_mask_
        rows, cols = np.where(graph_mask)
        if len(rows) == 0:
            rows, cols = self._training_rows_cols()
        return np.stack([rows, cols], axis=0)

    def _training_rows_cols(self) -> tuple[np.ndarray, np.ndarray]:
        assert self.valid_mask_ is not None
        return np.where(self.valid_mask_)

    @staticmethod
    def _log_positive(values, floor: float = EPS) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        if np.isnan(arr).any():
            finite_positive = arr[np.isfinite(arr) & (arr > floor)]
            fill_value = np.median(finite_positive) if len(finite_positive) else 1.0
            arr = np.where(np.isnan(arr), fill_value, arr)
        return np.log(np.maximum(arr, floor))

    @staticmethod
    def _signed_log1p(values) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.sign(arr) * np.log1p(np.abs(arr))


class CaballeroReinaGravityModel:
    """
    Log-linear gravity model for nationality-destination inflow targets.

    Default spec is GM-SMALL:
        log(flow) = intercept
            + beta_i log(pop_origin)
            + beta_j log(pop_destination)
            + gamma_i log(gdp_pc_origin)
            + gamma_j log(gdp_pc_destination)
            - delta log(distance)
            + period fixed effects

    Our pipeline contains zero flows, so the dependent variable is ``log1p(flow)``
    to keep the same target scale used everywhere else in the project. Positive
    covariates use natural logs on their raw levels.
    """

    def __init__(
        self,
        spec: CaballeroReinaSpec = CABALLERO_REINA_GM_SMALL,
        graph_data_dir: Path = GRAPH_DATA_DIR,
        clip_log_min: float = 0.0,
        clip_log_max: float = 25.0,
    ):
        self.spec = spec
        self.name = spec.name
        self.graph_data_dir = Path(graph_data_dir)
        self.clip_log_min = clip_log_min
        self.clip_log_max = clip_log_max

        self.model = LinearRegression()
        self.design_columns_: list[str] | None = None
        self.feature_columns_: list[str] | None = None
        self.years_: list[int] | None = None
        self.node_labels_: np.ndarray | None = None
        self.adj_matrices_: np.ndarray | None = None
        self.valid_mask_: np.ndarray | None = None
        self.inference_mask_: np.ndarray | None = None
        self.raw_targets_: np.ndarray | None = None
        self.observed_mask_: np.ndarray | None = None
        self.artifacts_: GraphArtifacts | None = None
        self.training_summary_: dict[str, object] = {}

    def fit(self, train_end_year: int, start_year: int | None = None):
        """Fit on all available valid corridors through ``train_end_year``."""
        self._load_graph()
        assert self.years_ is not None

        earliest_feature_safe_year = self.years_[0] + self.spec.feature_lag
        train_years = [
            y for y in self.years_
            if y <= train_end_year and y >= earliest_feature_safe_year
        ]
        if start_year is not None:
            train_years = [y for y in train_years if y >= start_year]
        if not train_years:
            raise ValueError("No training years selected for gravity model.")

        artifacts = self._artifacts()
        train_panel = self.build_panel(
            train_years,
            pair_mask=artifacts.training_edge_mask,
            state_flow=artifacts.finite_state_template(),
            include_truth=True,
        )
        eligible = train_panel["Target_Observed"].astype(bool)
        if self.spec.include_lagged_flow:
            eligible &= train_panel["Prev_Target_Observed"].astype(bool)
        train_panel = train_panel.loc[eligible].copy()
        if train_panel.empty:
            raise ValueError("No observed training rows remain for the gravity model.")
        x_train = self._fit_design(train_panel)
        y_train = train_panel["True_Log"].to_numpy(dtype=np.float64)

        self.model.fit(x_train, y_train)
        self.training_summary_ = {
            "model": self.name,
            "train_start_year": min(train_years),
            "train_end_year": max(train_years),
            "n_train_rows": int(len(train_panel)),
            "n_features": int(x_train.shape[1]),
            "feature_lag": int(self.spec.feature_lag),
            "target_scale": "log1p(flow)",
            "covariate_scale": "natural log of raw positive levels",
            "period_fixed_effects": bool(self.spec.include_period_fixed_effects),
            "included_features": ",".join(self._base_feature_columns(train_panel)),
            "missing_gm_large_features": (
                "working_age_ratio,middle_class_share,"
                "post_secondary_education_share,fertility_rate"
            ),
        }
        return self

    def predict_panel(self, years: list[int]) -> pd.DataFrame:
        """Sequentially predict selected years over the complete inference universe."""
        if self.design_columns_ is None:
            raise RuntimeError("Model must be fit before prediction.")
        run = self.predict_run(years)
        return run.ledger

    def fit_predict_matrix(
        self,
        train_end_year: int,
        predict_years: list[int],
        start_year: int | None = None,
    ) -> np.ndarray:
        """Fit the model and return a full ``(T, N, N)`` log prediction tensor."""
        return self.fit_predict_run(
            train_end_year=train_end_year,
            predict_years=predict_years,
            start_year=start_year,
        ).prediction_log

    def fit_predict_run(
        self,
        train_end_year: int,
        predict_years: list[int],
        start_year: int | None = None,
    ) -> SequentialRun:
        self.fit(train_end_year=train_end_year, start_year=start_year)
        return self.predict_run(predict_years)

    def predict_run(self, years: list[int]) -> SequentialRun:
        """Run target-free chronological inference after ``fit``."""
        if self.design_columns_ is None:
            raise RuntimeError("Model must be fit before prediction.")
        self._load_graph()
        assert self.years_ is not None
        year_to_idx = {year: idx for idx, year in enumerate(self.years_)}
        target_indices = [year_to_idx[year] for year in years]
        artifacts = self._artifacts()

        def predictor(target_idx, rows, cols, state_before):
            panel = self.build_panel(
                [artifacts.years[target_idx]],
                pair_mask=_pairs_to_mask(artifacts.inference_edge_mask, rows, cols),
                state_flow=state_before,
                include_truth=False,
            )
            design = self._transform_design(panel)
            pred_log = np.clip(self.model.predict(design), self.clip_log_min, self.clip_log_max)
            return PredictionBatch(pred_log=np.asarray(pred_log, dtype=np.float64))

        return run_sequential(artifacts, self.name, predictor, target_indices)

    def build_panel(
        self,
        years: list[int],
        *,
        pair_mask: np.ndarray | None = None,
        state_flow: np.ndarray | None = None,
        include_truth: bool = True,
    ) -> pd.DataFrame:
        """Build features from finite state; raw bilateral truth is opt-in only."""
        self._load_graph()
        assert self.node_labels_ is not None
        assert self.valid_mask_ is not None
        assert self.years_ is not None
        artifacts = self._artifacts()

        mask = self.valid_mask_ if pair_mask is None else np.asarray(pair_mask, dtype=bool)
        if mask.shape != self.valid_mask_.shape:
            raise AssertionError("Gravity pair mask is not aligned with graph artifacts.")
        rows, cols = np.where(mask)
        corridor_ids = np.array([f"{r}_{c}" for r, c in zip(rows, cols)])
        year_to_idx = {year: idx for idx, year in enumerate(self.years_)}
        finite_state = artifacts.finite_state_template() if state_flow is None else np.asarray(state_flow)
        if finite_state.shape != artifacts.shape or not np.all(np.isfinite(finite_state)):
            raise AssertionError("Gravity model requires an aligned finite state tensor.")

        frames = []
        for year in years:
            if year not in year_to_idx:
                raise ValueError(f"Year {year} is outside graph range {self.years_[0]}-{self.years_[-1]}.")

            t_idx = year_to_idx[year]
            feature_year = year - self.spec.feature_lag
            node_features = self._node_feature_frame(feature_year)
            resistance = get_dyadic_resistance(self.node_labels_, feature_year)
            stock_matrix = get_migration_stock_matrix(self.node_labels_, feature_year)

            observed = artifacts.observed_mask[t_idx, rows, cols]
            true_flow = np.full(len(rows), np.nan, dtype=np.float64)
            if include_truth:
                true_flow[observed] = artifacts.raw_targets[t_idx, rows, cols][observed]
            true_log = np.full(len(rows), np.nan, dtype=np.float64)
            if include_truth:
                true_log[observed] = np.log1p(true_flow[observed])
            if t_idx > 0:
                prev_flow = finite_state[t_idx - 1, rows, cols].astype(np.float64)
                prev_observed = artifacts.observed_mask[t_idx - 1, rows, cols]
            else:
                prev_flow = np.zeros_like(true_flow)
                prev_observed = np.zeros(len(rows), dtype=bool)
            prev_log = np.log1p(prev_flow)

            frame = pd.DataFrame(
                {
                    "Year_Idx": t_idx,
                    "Year": year,
                    "Feature_Year": feature_year,
                    "Source_Idx": rows,
                    "Target_Idx": cols,
                    "Corridor": corridor_ids,
                    "True_Flow": true_flow,
                    "True_Log": true_log,
                    "Target_Observed": observed,
                    "Prev_Target_Observed": prev_observed,
                    "Prev_Flow": prev_flow,
                    "Prev_Log": prev_log,
                    "True_Log_Surge": true_log - prev_log,
                    "log_population_origin": self._log_positive(node_features["Population"].to_numpy()[rows]),
                    "log_population_destination": self._log_positive(node_features["Population"].to_numpy()[cols]),
                    "log_gdp_pc_origin": self._log_positive(node_features["GDP_per_capita"].to_numpy()[rows]),
                    "log_gdp_pc_destination": self._log_positive(node_features["GDP_per_capita"].to_numpy()[cols]),
                    "log_distance": self._log_positive(resistance[rows, cols, 0]),
                }
            )

            if self.spec.include_lagged_flow:
                frame["log_lagged_flow"] = prev_log
            if self.spec.include_migrant_stock:
                frame["log_migrant_stock"] = np.log1p(np.maximum(stock_matrix[rows, cols], 0.0))
            if self.spec.include_contiguity:
                frame["contiguity"] = resistance[rows, cols, 1].astype(np.float64)
            if self.spec.include_common_language:
                frame["common_official_language"] = resistance[rows, cols, 2].astype(np.float64)
            if self.spec.include_unemployment:
                frame["log_unemployment_origin"] = self._log_positive(
                    node_features["Unemployment"].to_numpy()[rows],
                    floor=EPS,
                )
                frame["log_unemployment_destination"] = self._log_positive(
                    node_features["Unemployment"].to_numpy()[cols],
                    floor=EPS,
                )

            if self.spec.include_period_fixed_effects:
                frame["period"] = str(year)

            frames.append(frame)

        return pd.concat(frames, ignore_index=True)

    def _load_graph(self):
        if self.adj_matrices_ is not None:
            return

        artifacts = self._artifacts()
        self.node_labels_ = artifacts.node_labels
        self.adj_matrices_ = artifacts.finite_state_template()
        self.valid_mask_ = artifacts.training_edge_mask
        self.inference_mask_ = artifacts.inference_edge_mask
        self.raw_targets_ = artifacts.raw_targets
        self.observed_mask_ = artifacts.observed_mask
        self.years_ = list(artifacts.years)

    def _artifacts(self) -> GraphArtifacts:
        if self.artifacts_ is None:
            self.artifacts_ = GraphArtifacts.load(self.graph_data_dir)
        return self.artifacts_

    def _node_feature_frame(self, year: int) -> pd.DataFrame:
        assert self.node_labels_ is not None
        needed = ["Population", "GDP_per_capita", "Unemployment"]
        df = get_gravity_data(countries=self.node_labels_, year=year, features=needed)
        if df is None or len(df) == 0:
            df = pd.DataFrame({"iso3": self.node_labels_})

        df = df.set_index("iso3").reindex(self.node_labels_)
        for col in needed:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")
            positive = df[col].where(df[col] > 0)
            fill_value = positive.median()
            if not np.isfinite(fill_value):
                fill_value = 1.0
            df[col] = df[col].fillna(fill_value)
            df.loc[df[col] <= 0, col] = fill_value

        return df[needed]

    @staticmethod
    def _log_positive(values, floor: float = EPS) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        if np.isnan(arr).any():
            finite_positive = arr[np.isfinite(arr) & (arr > floor)]
            fill_value = np.median(finite_positive) if len(finite_positive) else 1.0
            arr = np.where(np.isnan(arr), fill_value, arr)
        return np.log(np.maximum(arr, floor))

    def _base_feature_columns(self, panel: pd.DataFrame) -> list[str]:
        excluded = {
            "Year_Idx",
            "Year",
            "Feature_Year",
            "Source_Idx",
            "Target_Idx",
            "Corridor",
            "True_Flow",
            "True_Log",
            "Target_Observed",
            "Prev_Target_Observed",
            "Prev_Flow",
            "Prev_Log",
            "True_Log_Surge",
            "period",
        }
        return [c for c in panel.columns if c not in excluded and not c.startswith("Pred_")]

    def _fit_design(self, panel: pd.DataFrame) -> np.ndarray:
        self.feature_columns_ = self._base_feature_columns(panel)
        design = panel[self.feature_columns_].copy()
        if self.spec.include_period_fixed_effects:
            design["period"] = panel["period"].astype(str)
            design = pd.get_dummies(design, columns=["period"], dtype=float)

        self.design_columns_ = design.columns.tolist()
        return design.to_numpy(dtype=np.float64)

    def _transform_design(self, panel: pd.DataFrame) -> np.ndarray:
        if self.feature_columns_ is None or self.design_columns_ is None:
            raise RuntimeError("Design matrix has not been fit.")
        design = panel[self.feature_columns_].copy()
        if self.spec.include_period_fixed_effects:
            design["period"] = panel["period"].astype(str)
            design = pd.get_dummies(design, columns=["period"], dtype=float)

        design = design.reindex(columns=self.design_columns_, fill_value=0.0)
        return design.to_numpy(dtype=np.float64)
