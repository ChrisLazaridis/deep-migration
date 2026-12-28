"""Graph baselines of Minakawa et al. (2022): a graph convolutional encoder and two decoders.

Every year is one graph. Its nodes are countries and its edges are the corridors with a flow the year
before. The graphs of all years are merged into one graph whose nodes are (year, country) pairs. The
networks forecast log(1 + flow) for every corridor row.
"""

import abc
import dataclasses
import random

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional
from torch_geometric import nn as geometric_nn

from deep_migration import registry
from deep_migration.models import base

# The economic mass of a country, as in gravity models.
LOG_MASS = (pl.col("gdp_per_capita").log() + pl.col("population").log()).alias("log_mass")
LOG_DISTANCE = pl.col("distance_km").log().alias("log_distance")


def _signed_log(name):
    """Build a logarithm that accepts negative values.

    Args:
        name: Name of a numeric column.

    Returns:
        A Polars expression with sign(x) * log(1 + |x|) of the column.
    """
    column = pl.col(name)
    return (column.sign() * column.abs().log1p()).alias(f"signed_log_{name}")


@dataclasses.dataclass
class CorridorGraph:
    """The merged graph of one table of corridors.

    Attributes:
        node_values: Inputs of every (year, country) node [nodes, node_channels], float32.
        edge_index: Origin and destination node of every graph edge [2, edges], int64.
        corridors: Origin and destination node of every table row [2, rows], int64.
        corridor_values: Inputs of every table row [rows, edge_channels], float32.
    """

    node_values: torch.Tensor
    edge_index: torch.Tensor
    corridors: torch.Tensor
    corridor_values: torch.Tensor


def country_nodes(rows, country_features):
    """List the (year, country) nodes of a table of corridors.

    Args:
        rows: Table with `year`, `origin`, `destination` and the country features of both sides.
        country_features: Names of the country features to keep.

    Returns:
        A table with `node` (0, 1, ...), `year`, `country` and the country features, sorted by
        year and country.
    """
    sides = []
    for side in ("origin", "destination"):
        columns = {name: f"{side}_{name}" for name in country_features}
        sides.append(rows.select("year", country=side, **columns))
    return pl.concat(sides).unique(["year", "country"]).sort("year", "country").with_row_index("node")


def corridor_nodes(rows, nodes):
    """Look up the two nodes of every corridor.

    Args:
        rows: Table with `year`, `origin` and `destination`.
        nodes: The table of `country_nodes` for these rows.

    Returns:
        An integer array with the origin and destination node of every row [2, rows].
    """
    numbered = rows.select("year", "origin", "destination")
    for side in ("origin", "destination"):
        numbers = nodes.select("year", pl.col("country").alias(side), pl.col("node").alias(f"{side}_node"))
        numbered = numbered.join(numbers, on=["year", side], how="left", maintain_order="left")
    return numbered.select("origin_node", "destination_node").to_numpy().T  # [2, rows]


def input_values(table, inputs):
    """Compute the input channels of a node or corridor table.

    Args:
        table: The table.
        inputs: Polars expressions, one per channel.

    Returns:
        A float64 array [table rows, channels].
    """
    return table.select(inputs).cast(pl.Float64).to_numpy()  # [table rows, channels]


class GraphEncoder(nn.Module):
    """Turns node inputs into embeddings with graph convolutions."""

    def __init__(self, node_channels, layers, embedding_dim, dropout):
        """Create the convolutions.

        Args:
            node_channels: Number of inputs of a node.
            layers: Number of graph convolutions.
            embedding_dim: Size of a node embedding.
            dropout: Dropout probability after every convolution.
        """
        super().__init__()
        sizes = [node_channels] + [embedding_dim] * layers
        self.convolutions = nn.ModuleList(geometric_nn.GCNConv(size, embedding_dim) for size in sizes[:-1])
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_values, edge_index):
        """Embed every node.

        Args:
            node_values: Node inputs [nodes, node_channels], float32.
            edge_index: Graph edges [2, edges], int64.

        Returns:
            Node embeddings [nodes, embedding_dim].
        """
        embeddings = node_values  # [nodes, node_channels]
        for convolution in self.convolutions:
            embeddings = self.dropout(functional.relu(convolution(embeddings, edge_index)))  # [nodes, embedding_dim]
        return embeddings  # [nodes, embedding_dim]


class GravityDecoder(nn.Module):
    """Forecasts from origin embedding + destination embedding - corridor inputs."""

    def __init__(self, embedding_dim):
        """Create the linear layer.

        Args:
            embedding_dim: Size of a node embedding. At least the number of corridor inputs.
        """
        super().__init__()
        self.output = nn.Linear(embedding_dim, 1)

    def forward(self, origins, destinations, corridor_values):
        """Forecast every corridor.

        Args:
            origins: Embeddings of the origins [rows, embedding_dim].
            destinations: Embeddings of the destinations [rows, embedding_dim].
            corridor_values: Corridor inputs [rows, edge_channels].

        Returns:
            Forecasts of log(1 + flow) [rows].
        """
        missing = origins.shape[1] - corridor_values.shape[1]
        padded = functional.pad(corridor_values, (0, missing))  # [rows, embedding_dim]
        return self.output(origins + destinations - padded).squeeze(-1)  # [rows]


class MlpDecoder(nn.Module):
    """Forecasts from the two embeddings and the corridor inputs with a small neural network."""

    def __init__(self, embedding_dim, edge_channels, hidden_width, dropout):
        """Create the layers.

        Args:
            embedding_dim: Size of a node embedding.
            edge_channels: Number of corridor inputs.
            hidden_width: Size of the two hidden layers.
            dropout: Dropout probability after every hidden layer.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(2 * embedding_dim + edge_channels, hidden_width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_width, hidden_width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_width, 1),
        )

    def forward(self, origins, destinations, corridor_values):
        """Forecast every corridor.

        Args:
            origins: Embeddings of the origins [rows, embedding_dim].
            destinations: Embeddings of the destinations [rows, embedding_dim].
            corridor_values: Corridor inputs [rows, edge_channels].

        Returns:
            Forecasts of log(1 + flow) [rows].
        """
        joined = torch.cat([origins, destinations, corridor_values], dim=1)  # [rows, 2 * embedding_dim + edge_channels]
        return self.layers(joined).squeeze(-1)  # [rows]


class GraphNetwork(nn.Module):
    """An encoder for the countries followed by a decoder for the corridors."""

    def __init__(self, encoder, decoder):
        """Join the two parts.

        Args:
            encoder: A `GraphEncoder`.
            decoder: A `GravityDecoder` or `MlpDecoder`.
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, graph):
        """Forecast every corridor of a graph.

        Args:
            graph: A `CorridorGraph` on the device of the network.

        Returns:
            Forecasts of log(1 + flow) [rows].
        """
        embeddings = self.encoder(graph.node_values, graph.edge_index)  # [nodes, embedding_dim]
        origins = embeddings[graph.corridors[0]]  # [rows, embedding_dim]
        destinations = embeddings[graph.corridors[1]]  # [rows, embedding_dim]
        return self.decoder(origins, destinations, graph.corridor_values)  # [rows]


class GraphBaseline(base.Baseline, base.MigrationModel):
    """What the graph baselines share: the graph, the training and the search.

    Subclasses say which inputs they use and create their decoder.

    Attributes:
        node_inputs: Polars expressions, one per node channel.
        edge_inputs: Polars expressions, one per corridor channel.
        embedding_dims: Embedding sizes the search chooses from.
        MAX_EPOCHS: Last epoch of `fit_with_checkpoints`.
        CHECKPOINT_INTERVAL: Epochs between two checkpoints.
    """

    include_unreported = True
    pair_features = ("distance_km",)
    country_features = ("gdp_per_capita", "population")
    node_inputs = (LOG_MASS,)
    edge_inputs = (LOG_DISTANCE,)
    embedding_dims = ()
    trials = 40
    MAX_EPOCHS = 1000
    CHECKPOINT_INTERVAL = 10

    def __init__(
        self,
        encoder_layers=2,
        learning_rate=0.01,
        weight_decay=1e-5,
        dropout=0.1,
        embedding_dim=8,
        epochs=200,
    ):
        """Keep the settings.

        Args:
            encoder_layers: Number of graph convolutions.
            learning_rate: Step size of Adam.
            weight_decay: Weight decay of Adam.
            dropout: Dropout probability.
            embedding_dim: Size of a node embedding.
            epochs: Number of training steps of `fit`, each on the whole graph.
        """
        self.encoder_layers = encoder_layers
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.embedding_dim = embedding_dim
        self.epochs = epochs

    @classmethod
    def suggest(cls, trial):
        """Choose the settings of one trial.

        Args:
            trial: An Optuna trial.

        Returns:
            A dict of constructor arguments, without `epochs`.
        """
        return {
            "encoder_layers": trial.suggest_categorical("encoder_layers", [1, 2]),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 2e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "embedding_dim": trial.suggest_categorical("embedding_dim", list(cls.embedding_dims)),
        }

    @abc.abstractmethod
    def _build_decoder(self, edge_channels):
        """Create the decoder.

        Args:
            edge_channels: Number of corridor inputs.

        Returns:
            A module that maps origins, destinations and corridor inputs to forecasts [rows].
        """

    def fit(self, train, seed):
        """Train on the merged graph of the training years for `epochs` steps.

        Args:
            train: Training rows as described in `MigrationModel`, with `flow`.
            seed: Seed of the initial weights and the dropout.
        """
        graph, target, weight = self._prepare_training(train, seed)
        for _ in self._train_epochs(graph, target, weight, self.epochs):
            pass
        self.network.cpu()

    def fit_with_checkpoints(self, train, rows, seed):
        """Train up to `MAX_EPOCHS` and forecast at every checkpoint.

        Args:
            train: The training rows, with `flow`.
            rows: The rows to forecast.
            seed: Seed of the initial weights and the dropout.

        Returns:
            A dict from epoch (1 and every multiple of `CHECKPOINT_INTERVAL`) to the forecasts
            [rows] after that epoch, float64.
        """
        graph, target, weight = self._prepare_training(train, seed)
        forecast_graph = self._build_graph(rows)
        forecasts = {}
        for epoch in self._train_epochs(graph, target, weight, self.MAX_EPOCHS):
            if epoch == 1 or epoch % self.CHECKPOINT_INTERVAL == 0:
                forecasts[epoch] = self._forecast(forecast_graph)  # [rows]
        self.network.cpu()
        return forecasts

    def predict(self, rows):
        """Forecast one value per row.

        Args:
            rows: Rows as described in `MigrationModel`, without `flow`.

        Returns:
            A float64 array [rows] with the expected number of migrants, in the order of the rows.
        """
        self.network.to(self.device)
        return self._forecast(self._build_graph(rows))  # [rows]

    def _prepare_training(self, train, seed):
        """Seed everything, fit the input scales and create the network.

        Args:
            train: The training rows, with `flow`.
            seed: Seed of the initial weights and the dropout.

        Returns:
            The `CorridorGraph` of the rows, the targets [rows] and the loss weights [rows].
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self._fit_scales(train)
        graph = self._build_graph(train)
        target, weight = self._build_targets(train)  # [rows], [rows]
        # The encoder has to be created before the decoder: the initial weights depend on the order.
        encoder = GraphEncoder(len(self.node_inputs), self.encoder_layers, self.embedding_dim, self.dropout)
        decoder = self._build_decoder(len(self.edge_inputs))
        self.network = GraphNetwork(encoder, decoder).to(self.device)
        return graph, target, weight

    def _train_epochs(self, graph, target, weight, epochs):
        """Train the network one step at a time.

        Args:
            graph: The `CorridorGraph` of the training rows.
            target: log(1 + flow) of every row [rows].
            weight: Weight of every row in the loss [rows].
            epochs: Number of steps.

        Yields:
            The number of the epoch that has just been trained, starting at 1.
        """
        optimiser = torch.optim.Adam(
            self.network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        for epoch in range(1, epochs + 1):
            self.network.train()
            optimiser.zero_grad()
            loss = (weight * (self.network(graph) - target) ** 2).sum()  # scalar
            loss.backward()
            optimiser.step()
            yield epoch

    def _forecast(self, graph):
        """Forecast every row of a graph, in evaluation mode and without gradients.

        Args:
            graph: A `CorridorGraph` on `device`.

        Returns:
            A float64 array [rows] with the expected number of migrants.
        """
        self.network.eval()
        with torch.no_grad():
            output = self.network(graph)  # [rows]
        return np.expm1(output.cpu().numpy().astype(np.float64))  # [rows]

    def _build_targets(self, rows):
        """Return what the loss compares the forecasts with.

        The loss is the mean over the years of the mean squared error of each year. Rows without a
        reported flow get weight 0.

        Args:
            rows: The training rows, with `flow`.

        Returns:
            Targets log(1 + flow) [rows] and weights [rows], both float32 on `device`.
        """
        reported = pl.col("flow").is_not_null()
        years = rows.filter(reported)["year"].n_unique()
        table = rows.select(
            target=pl.col("flow").fill_null(0).log1p(),
            weight=pl.when(reported).then(1 / (reported.sum().over("year") * years)).otherwise(0),
        )
        target = torch.tensor(table["target"].to_numpy(), dtype=torch.float32, device=self.device)  # [rows]
        weight = torch.tensor(table["weight"].to_numpy(), dtype=torch.float32, device=self.device)  # [rows]
        return target, weight

    def _fit_scales(self, train):
        """Leave the inputs as they are, as in the paper.

        Args:
            train: The training rows.
        """
        self.node_mean, self.node_std = 0.0, 1.0
        self.edge_mean, self.edge_std = 0.0, 1.0

    def _build_graph(self, rows):
        """Turn a table of corridors into the merged graph of its years.

        Args:
            rows: Table as described in `MigrationModel`.

        Returns:
            A `CorridorGraph` on `device`.
        """
        nodes = country_nodes(rows, self.country_features)
        node_values = input_values(nodes, self.node_inputs)  # [nodes, node_channels]
        node_values = (node_values - self.node_mean) / self.node_std  # [nodes, node_channels]
        edge_values = input_values(rows, self.edge_inputs)  # [rows, edge_channels]
        edge_values = (edge_values - self.edge_mean) / self.edge_std  # [rows, edge_channels]

        corridors = torch.tensor(corridor_nodes(rows, nodes), dtype=torch.long, device=self.device)  # [2, rows]
        has_flow = torch.tensor((rows["previous_flow_1"] > 0).to_numpy(), device=self.device)  # [rows]
        return CorridorGraph(
            node_values=torch.tensor(node_values, dtype=torch.float32, device=self.device),  # [nodes, node_channels]
            edge_index=corridors[:, has_flow],  # [2, edges]
            corridors=corridors,  # [2, rows]
            corridor_values=torch.tensor(edge_values, dtype=torch.float32, device=self.device),  # [rows, edge_channels]
        )


@registry.register_model("minakawa_ggae_gravity")
class MinakawaGravity(GraphBaseline):
    """Graph encoder with a gravity decoder."""

    embedding_dims = (1, 4, 8, 16)

    def _build_decoder(self, edge_channels):
        """Create the gravity decoder.

        Args:
            edge_channels: Number of corridor inputs. Not needed, the decoder pads them.

        Returns:
            A `GravityDecoder`.
        """
        return GravityDecoder(self.embedding_dim)


class MlpGraphBaseline(GraphBaseline):
    """A graph baseline with a neural network as decoder.

    Attributes:
        hidden_widths: Hidden layer sizes the search chooses from.
    """

    hidden_widths = ()

    def __init__(
        self,
        encoder_layers=2,
        learning_rate=0.01,
        weight_decay=1e-5,
        dropout=0.1,
        embedding_dim=16,
        hidden_width=64,
        epochs=200,
    ):
        """Keep the settings.

        Args:
            encoder_layers: Number of graph convolutions.
            learning_rate: Step size of Adam.
            weight_decay: Weight decay of Adam.
            dropout: Dropout probability.
            embedding_dim: Size of a node embedding.
            hidden_width: Size of the hidden layers of the decoder.
            epochs: Number of training steps of `fit`, each on the whole graph.
        """
        super().__init__(encoder_layers, learning_rate, weight_decay, dropout, embedding_dim, epochs)
        self.hidden_width = hidden_width

    @classmethod
    def suggest(cls, trial):
        """Choose the settings of one trial.

        Args:
            trial: An Optuna trial.

        Returns:
            A dict of constructor arguments, without `epochs`.
        """
        settings = super().suggest(trial)
        settings["hidden_width"] = trial.suggest_categorical("hidden_width", list(cls.hidden_widths))
        return settings

    def _build_decoder(self, edge_channels):
        """Create the neural decoder.

        Args:
            edge_channels: Number of corridor inputs.

        Returns:
            An `MlpDecoder`.
        """
        return MlpDecoder(self.embedding_dim, edge_channels, self.hidden_width, self.dropout)


@registry.register_model("minakawa_mlp_paper")
class MinakawaMlpPaper(MlpGraphBaseline):
    """Graph encoder with a neural decoder, fed the inputs of the paper."""

    embedding_dims = (4, 8, 16, 32)
    hidden_widths = (16, 32, 64, 128)


@registry.register_model("minakawa_mlp_rich")
class MinakawaMlpRich(MlpGraphBaseline):
    """Graph encoder with a neural decoder, fed many standardised covariates."""

    needs_reported_previous = True
    pair_features = (
        "distance_km",
        "shares_border",
        "common_official_language",
        "colonial_tie",
        "visa_needed",
        "migrant_stock",
    )
    country_features = (
        "gdp_per_capita",
        "population",
        "inflation",
        "unemployment",
        "foreign_investment",
        "trade_share",
        "urban_share",
        "women_in_labour_force",
        "under5_mortality",
        "life_expectancy",
        "conflict_deaths",
        "share_christian",
        "share_jewish",
        "share_muslim",
        "share_hindu",
        "share_buddhist",
        "share_not_religious",
    )
    node_inputs = (
        LOG_MASS,
        pl.col("gdp_per_capita").log().alias("log_gdp_per_capita"),
        pl.col("population").log().alias("log_population"),
        pl.col("inflation"),
        pl.col("unemployment"),
        _signed_log("foreign_investment"),
        _signed_log("trade_share"),
        pl.col("urban_share"),
        pl.col("women_in_labour_force"),
        _signed_log("under5_mortality"),
        pl.col("life_expectancy"),
        pl.col("conflict_deaths").log1p().alias("log_conflict_deaths"),
        (pl.col("conflict_deaths") >= 25).alias("conflict"),
        (pl.col("conflict_deaths") >= 1000).alias("war"),
        pl.col("share_christian"),
        pl.col("share_jewish"),
        pl.col("share_muslim"),
        pl.col("share_hindu"),
        pl.col("share_buddhist"),
        pl.col("share_not_religious"),
    )
    edge_inputs = (
        LOG_DISTANCE,
        pl.col("shares_border"),
        pl.col("common_official_language"),
        pl.col("colonial_tie"),
        pl.col("visa_needed"),
        pl.col("migrant_stock").log1p().alias("log_migrant_stock"),
        pl.col("previous_flow_1").log1p().alias("log_previous_flow"),
    )
    embedding_dims = (8, 16, 32, 64)
    hidden_widths = (32, 64, 128, 256)

    def _fit_scales(self, train):
        """Keep the mean and standard deviation of every input over the training rows.

        Nodes are counted once each. Corridors include those without a reported flow. An input that
        never changes is only centred.

        Args:
            train: The training rows.
        """
        nodes = country_nodes(train, self.country_features)
        node_values = input_values(nodes, self.node_inputs)  # [nodes, node_channels]
        edge_values = input_values(train, self.edge_inputs)  # [rows, edge_channels]
        self.node_mean = node_values.mean(axis=0)  # [node_channels]
        self.node_std = np.where(node_values.std(axis=0) == 0, 1, node_values.std(axis=0))  # [node_channels]
        self.edge_mean = edge_values.mean(axis=0)  # [edge_channels]
        self.edge_std = np.where(edge_values.std(axis=0) == 0, 1, edge_values.std(axis=0))  # [edge_channels]
