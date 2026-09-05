"""
Models/tower_b.py
-----------------
Tower B: The Node Physics Expert.
Responsibilities:
1. Takes in node-level sequences for Econ, Conflict, and Social features.
2. Uses separate GRUs for each domain to capture temporal dynamics.
3. Outputs both predictions and a combined embedding for downstream fusion.
Key Features:
- Flexible hidden dimensions for each domain (Econ, Conflict, Social).
- Dropout for regularization.
- Training wrapper that handles batching, optimization, and embedding extraction.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm

# -----------------------------------------------------------------------------
# 1. The Ensemble Network
# -----------------------------------------------------------------------------
class NodeExpertNetwork(nn.Module):
    def __init__(self, 
                 dim_econ, dim_conf, dim_soc, 
                 hidden_econ=16, hidden_conf=8, hidden_soc=16, 
                 dropout=0.1):
        super(NodeExpertNetwork, self).__init__()
        
        # --- Expert 1: The Economist ---
        self.gru_econ = nn.GRU(
            input_size=dim_econ, hidden_size=hidden_econ,
            num_layers=1, batch_first=True
        )
        self.norm_econ = nn.LayerNorm(hidden_econ, elementwise_affine=True)
        self.head_econ = nn.Linear(hidden_econ, dim_econ)
        
        # --- Expert 2: The War Correspondent ---
        self.gru_conf = nn.GRU(
            input_size=dim_conf, hidden_size=hidden_conf,
            num_layers=1, batch_first=True
        )
        self.norm_conf = nn.LayerNorm(hidden_conf, elementwise_affine=True)
        self.head_conf = nn.Linear(hidden_conf, dim_conf)
        
        # --- Expert 3: The Sociologist ---
        self.gru_soc = nn.GRU(
            input_size=dim_soc, hidden_size=hidden_soc,
            num_layers=1, batch_first=True
        )
        self.norm_soc = nn.LayerNorm(hidden_soc, elementwise_affine=True)
        self.head_soc = nn.Linear(hidden_soc, dim_soc)
        # Recurrent dropout is ignored by PyTorch for a one-layer GRU.
        # Apply the sampled value explicitly to each expert representation.
        self.representation_dropout = nn.Dropout(float(dropout))
        
    def branch_representations(self, x_econ, x_conf, x_soc):
        """Return each terminal GRU hidden state before and after branch normalization."""
        _, h_econ = self.gru_econ(x_econ)
        raw_econ = h_econ.squeeze(0)
        _, h_conf = self.gru_conf(x_conf)
        raw_conf = h_conf.squeeze(0)
        _, h_soc = self.gru_soc(x_soc)
        raw_soc = h_soc.squeeze(0)
        return {
            "economic": (raw_econ, self.norm_econ(raw_econ)),
            "conflict": (raw_conf, self.norm_conf(raw_conf)),
            "social": (raw_soc, self.norm_soc(raw_soc)),
        }

    def forward_with_branch_representations(self, x_econ, x_conf, x_soc):
        """Run the model once and retain pre-dropout branch diagnostics."""
        branches = self.branch_representations(x_econ, x_conf, x_soc)
        h_econ = self.representation_dropout(branches["economic"][1])
        h_conf = self.representation_dropout(branches["conflict"][1])
        h_soc = self.representation_dropout(branches["social"][1])
        predictions = (
            self.head_econ(h_econ),
            self.head_conf(h_conf),
            self.head_soc(h_soc),
        )
        return predictions, torch.cat([h_econ, h_conf, h_soc], dim=1), branches

    def forward(self, x_econ, x_conf, x_soc):
        predictions, representation, _ = self.forward_with_branch_representations(x_econ, x_conf, x_soc)
        return predictions, representation

# -----------------------------------------------------------------------------
# 2. The Training Wrapper
# -----------------------------------------------------------------------------
class TowerB_NodeExpert:
    def __init__(self, 
                 dim_econ=5, dim_conf=3, dim_soc=9, 
                  hidden_econ=16, hidden_conf=8, hidden_soc=16, 
                 lr=0.001, dropout=0.1, gradient_clip_norm=1.0,
                 device=None):
        
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[Tower B] Device: {self.device}")
        
        self.model = NodeExpertNetwork(
            dim_econ, dim_conf, dim_soc, 
            hidden_econ, hidden_conf, hidden_soc, 
            dropout
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.gradient_clip_norm = float(gradient_clip_norm)
        if self.gradient_clip_norm <= 0.0:
            raise ValueError("gradient_clip_norm must be positive.")
        self.history = {}

    def fit(self, inputs_train, targets_train, inputs_val=None, targets_val=None, 
            epochs=50, batch_size=2048):
        
        train_loader = self._make_loader(inputs_train, targets_train, batch_size, shuffle=True)
        val_loader = self._make_loader(inputs_val, targets_val, batch_size, shuffle=False) if inputs_val else None
            
        self.history = {'Loss': [], 'Val_Loss': []}
        
        loop = tqdm(range(epochs), desc="Training Tower B")
        for epoch in loop:
            self.model.train()
            ep_loss = 0
            count = 0
            
            for batch in train_loader:
                xe, xc, xs = batch[0].to(self.device), batch[1].to(self.device), batch[2].to(self.device)
                ye, yc, ys = batch[3].to(self.device), batch[4].to(self.device), batch[5].to(self.device)
                
                self.optimizer.zero_grad()
                (p_e, p_c, p_s), _ = self.model(xe, xc, xs)
                loss = self.criterion(p_e, ye) + self.criterion(p_c, yc) + self.criterion(p_s, ys)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip_norm,
                    error_if_nonfinite=True,
                )
                self.optimizer.step()
                
                ep_loss += loss.item() * xe.size(0)
                count += xe.size(0)
                
            self.history['Loss'].append(ep_loss / count)
            
            if val_loader:
                self.model.eval()
                val_loss = 0
                v_count = 0
                with torch.no_grad():
                    for batch in val_loader:
                        xe, xc, xs = batch[0].to(self.device), batch[1].to(self.device), batch[2].to(self.device)
                        ye, yc, ys = batch[3].to(self.device), batch[4].to(self.device), batch[5].to(self.device)
                        (p_e, p_c, p_s), _ = self.model(xe, xc, xs)
                        l = self.criterion(p_e, ye) + self.criterion(p_c, yc) + self.criterion(p_s, ys)
                        val_loss += l.item() * xe.size(0)
                        v_count += xe.size(0)
                self.history['Val_Loss'].append(val_loss / v_count)
                loop.set_postfix({"L": f"{ep_loss/count:.3f}", "VL": f"{val_loss/v_count:.3f}"})
            else:
                loop.set_postfix({"L": f"{ep_loss/count:.3f}"})
            
    def get_embedding(self, inputs_dict, batch_size=2048):
        self.model.eval()
        dummy_targets = {k: torch.zeros((v.shape[0], 1)) for k, v in inputs_dict.items()}
        loader = self._make_loader(inputs_dict, dummy_targets, batch_size, shuffle=False)
        embs = []
        with torch.no_grad():
            for batch in loader:
                xe, xc, xs = batch[0].to(self.device), batch[1].to(self.device), batch[2].to(self.device)
                _, h = self.model(xe, xc, xs)
                embs.append(h.cpu().numpy())
        return np.vstack(embs)

    def _make_loader(self, inputs, targets, batch_size, shuffle):
        tensors = []
        for domain in ['x_econ', 'x_conf', 'x_soc']:
            d = inputs[domain]
            if not torch.is_tensor(d): d = torch.tensor(d, dtype=torch.float32)
            tensors.append(d)
        for domain in ['x_econ', 'x_conf', 'x_soc']:
            d = targets[domain]
            if not torch.is_tensor(d): d = torch.tensor(d, dtype=torch.float32)
            tensors.append(d)
        return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)
