"""
tower_a.py
------------------------------------------------------
1. ResidualGATEncoder: Updated to support variable depth (num_layers).
2. VICRegProjector: Unchanged.
3. VICRegLoss: Unchanged.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


# Selected by the finalized Tower-A training configuration.  Keep this shared
# default so training, Fusion caches, and target-free inference instantiate the
# same residual encoder geometry unless an explicit experimental override is
# supplied.
DEFAULT_RESIDUAL_ALPHA = 0.29062432978792957

# -----------------------------------------------------------------------------
# 1. The Encoder (Feature Extractor) - UPDATED
# -----------------------------------------------------------------------------
class ResidualGATEncoder(nn.Module):
    """
    GATv2 Encoder with Initial Residuals (GCNII style).
    Now supports variable depth via num_layers.
    """
    def __init__(
        self, 
        in_dim: int, 
        hidden_dim: int, 
        out_dim: int, 
        num_layers: int = 2,  # <--- Added Argument
        heads: int = 4, 
        dropout: float = 0.2,
        alpha: float = DEFAULT_RESIDUAL_ALPHA,
        edge_dim: int = 2, 
        device: str = None
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.alpha = alpha
        self.dropout = dropout
        self.num_layers = num_layers
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[ResidualGATEncoder] Layers: {num_layers} | Device: {self.device}")

        # Feature Projection
        self.project_in = nn.Linear(in_dim, hidden_dim * heads)
        
        # GAT Layers List
        self.layers = nn.ModuleList()
        
        # Layer 1 (Input -> Hidden)
        self.layers.append(GATv2Conv(
            hidden_dim * heads, hidden_dim, 
            heads=heads, dropout=dropout, 
            concat=True, edge_dim=edge_dim 
        ))
        
        # Middle Layers (Hidden -> Hidden)
        # Note: Previous layer output size was hidden_dim * heads (due to concat=True)
        for _ in range(num_layers - 2):
            self.layers.append(GATv2Conv(
                hidden_dim * heads, hidden_dim, 
                heads=heads, dropout=dropout, 
                concat=True, edge_dim=edge_dim 
            ))
            
        # Final Layer (Hidden -> Out)
        # Takes input from last hidden layer (size hidden_dim * heads)
        self.layers.append(GATv2Conv(
            hidden_dim * heads, out_dim, 
            heads=1, dropout=dropout, 
            concat=False, edge_dim=edge_dim 
        ))
        
        # Skip connection projection
        self.skip_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        # The single representation boundary used by both pretraining and downstream use.
        self.representation_norm = nn.LayerNorm(out_dim, elementwise_affine=True)
        
        self.to(self.device)

    def forward_representations(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw and boundary-normalized representations from one GAT pass."""
        # Store initial features
        h0 = x
        
        # Project
        h = self.project_in(x)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        
        # Pass through GAT layers
        for i, conv in enumerate(self.layers):
            h = conv(h, edge_index, edge_attr=edge_attr)
            
            # Apply activation/dropout to all except the very last output?
            # Usually GAT outputs raw logits at the end, but for embedding we might want norm.
            # Let's keep ELU for intermediate layers.
            if i < self.num_layers - 1:
                h = F.elu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        
        # Residual Connection (GCNII style: combine final output with initial input)
        h_skip = self.skip_proj(h0)
        raw_representation = (1 - self.alpha) * h + self.alpha * h_skip
        normalized_representation = self.representation_norm(raw_representation)
        return raw_representation, normalized_representation

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.forward_representations(x, edge_index, edge_attr)[1]

# -----------------------------------------------------------------------------
# 2. The Projector (Unchanged)
# -----------------------------------------------------------------------------
class VICRegProjector(nn.Module):
    def __init__(self, in_dim: int, expand_dim: int = 512, device: str = None):
        super().__init__()
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.net = nn.Sequential(
            nn.Linear(in_dim, expand_dim),
            nn.BatchNorm1d(expand_dim),
            nn.ReLU(),
            nn.Linear(expand_dim, expand_dim),
            nn.BatchNorm1d(expand_dim),
            nn.ReLU(),
            nn.Linear(expand_dim, expand_dim)
        )
        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# -----------------------------------------------------------------------------
# 3. The Loss (Unchanged)
# -----------------------------------------------------------------------------
class VICRegLoss(nn.Module):
    def __init__(self, sim_coeff: float = 25.0, std_coeff: float = 25.0, cov_coeff: float = 1.0, device: str = None):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> dict:
        batch_size = z1.size(0)
        num_features = z1.size(1)
        
        repr_loss = F.mse_loss(z1, z2)

        std_z1 = torch.sqrt(z1.var(dim=0) + 1e-04)
        std_z2 = torch.sqrt(z2.var(dim=0) + 1e-04)
        std_loss = torch.mean(F.relu(1 - std_z1)) / 2 + torch.mean(F.relu(1 - std_z2)) / 2

        z1 = z1 - z1.mean(dim=0)
        z2 = z2 - z2.mean(dim=0)
        
        cov_z1 = (z1.T @ z1) / (batch_size - 1)
        cov_z2 = (z2.T @ z2) / (batch_size - 1)
        
        cov_loss = self.off_diagonal(cov_z1).pow_(2).sum().div(num_features) + \
                   self.off_diagonal(cov_z2).pow_(2).sum().div(num_features)

        loss = (self.sim_coeff * repr_loss + 
                self.std_coeff * std_loss + 
                self.cov_coeff * cov_loss)
        
        return {
            "loss": loss, # Returns tensor for backward
            "inv": repr_loss.item(),
            "var": std_loss.item(),
            "cov": cov_loss.item()
        }

    def off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
