"""Path-independent Minakawa GGAE core used by scoped HPO adapters."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class MinakawaGGAESpec:
    def __init__(self, *, name: str, encoder_layers: int, decoder: str, embedding_dim: int,
                 mlp_hidden_dim: int, lr: float, weight_decay: float, dropout: float, seed: int = 42):
        self.name = name; self.encoder_layers = encoder_layers; self.decoder = decoder
        self.embedding_dim = embedding_dim; self.mlp_hidden_dim = mlp_hidden_dim
        self.lr = lr; self.weight_decay = weight_decay; self.dropout = dropout; self.seed = seed


class MinakawaTorchGGAE(nn.Module):
    """The repository encoder/decoder without graph-directory ownership."""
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
                nn.Linear(2 * self.embedding_dim + edge_dim, spec.mlp_hidden_dim), nn.ReLU(), nn.Dropout(spec.dropout),
                nn.Linear(spec.mlp_hidden_dim, spec.mlp_hidden_dim), nn.ReLU(), nn.Dropout(spec.dropout),
                nn.Linear(spec.mlp_hidden_dim, 1),
            )
        else:
            raise ValueError(spec.decoder)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = x
        for conv in self.encoder_layers:
            h = F.relu(conv(h, edge_index)); h = self.dropout(h)
        return h

    def decode(self, z: torch.Tensor, pair_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = pair_index
        z_src, z_dst = z[src], z[dst]
        if self.spec.decoder == "gravity":
            if edge_attr.shape[1] < self.embedding_dim:
                edge_attr = F.pad(edge_attr, (0, self.embedding_dim - edge_attr.shape[1]))
            return self.gravity_head(z_src + z_dst - edge_attr[:, :self.embedding_dim]).squeeze(-1)
        return self.decoder_net(torch.cat([z_src, z_dst, edge_attr], dim=-1)).squeeze(-1)
