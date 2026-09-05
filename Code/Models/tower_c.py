"""Tower C: Edge Expert Network for Temporal Migration Prediction
------------------------------------------------------
This module defines the Edge Expert Network (Tower C) for temporal migration prediction.
Key Features:
1. GRU-based architecture that processes dynamic sequences of edge features.
2. Dual heads for both future prediction and past reconstruction (autoencoding).
3. Regularization on the embedding space to encourage rich, non-collapsed representations.
4. Flexible hyperparameters for hidden dimensions, dropout, and loss weights.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import copy

class EdgeExpertNetwork(nn.Module):
    def __init__(self, static_dim, dynamic_dim, hidden_dim, seq_len, dropout=0.0):
        super(EdgeExpertNetwork, self).__init__()
        self.seq_len = seq_len
        self.dynamic_dim = dynamic_dim
        
        # 1. Context (Static -> h0)
        self.context_init = nn.Sequential(
            nn.Linear(static_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        
        # 2. Encoder (Sequence -> h_T)
        self.gru = nn.GRU(
            input_size=dynamic_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        # A one-layer GRU ignores its recurrent dropout argument.
        self.representation_dropout = nn.Dropout(float(dropout))
        
        # 3. Prediction Head (h_T -> y_{t+1})
        self.head_pred = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 4. Reconstruction Decoder (h_T -> Sequence) [NEW]
        # We try to regenerate the input sequence from the compressed thought
        self.decoder_fc = nn.Linear(hidden_dim, seq_len * dynamic_dim)

    def forward(self, static_feats, dynamic_seq):
        """
        Returns:
            pred: Scalar prediction for t+1
            recon: Reconstructed sequence [Batch, Seq, Feats]
            h_T:  Embedding
        """
        # Init h0
        h0 = self.context_init(static_feats).unsqueeze(0)
        
        # Encoder
        _, h_n = self.gru(dynamic_seq, h0)
        h_T = self.representation_dropout(h_n[-1])
        
        # Head A: Predict Future
        pred = self.head_pred(h_T)
        
        # Head B: Reconstruct Past
        recon_flat = self.decoder_fc(h_T)
        recon = recon_flat.view(-1, self.seq_len, self.dynamic_dim)
        
        return pred, recon, h_T

class TowerC_EdgeExpert:
    def __init__(self, static_dim=4, dynamic_dim=3, hidden_dim=32, seq_len=5, lr=0.001, dropout=0.1, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[Tower C] Device: {self.device}")
        
        self.model = EdgeExpertNetwork(static_dim, dynamic_dim, hidden_dim, seq_len, dropout).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # Losses
        self.criterion_pred = nn.HuberLoss(reduction='none') 
        self.criterion_recon = nn.MSELoss() # Standard reconstruction loss
        
        self.history = {}

    # --- HELPER: Covariance Loss (Decorrelation) ---
    def off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def fit(self, 
            X_static, X_dyn, y, 
            X_static_val=None, X_dyn_val=None, y_val=None, 
            epochs=30, batch_size=4096, 
            shock_weight=5.0, 
            recon_weight=0.3,
            # NEW GUARDRAILS
            std_weight=10.0,   # Force variance > 1
            cov_weight=5.0):   # Force correlation -> 0
        
        train_loader = self._make_loader(X_static, X_dyn, y, batch_size, shuffle=True)
        
        self.history = {'Loss': [], 'Pred': [], 'Recon': [], 'Reg': []}
        
        loop = tqdm(range(epochs), desc="Training Tower C")
        for epoch in loop:
            self.model.train()
            ep_loss = 0; ep_pred = 0; ep_recon = 0; ep_reg = 0
            count = 0
            
            for s, d, y_true in train_loader:
                s, d, y_true = s.to(self.device), d.to(self.device), y_true.to(self.device).view(-1, 1)
                
                self.optimizer.zero_grad()
                
                # Forward returns Prediction, Reconstruction, and EMBEDDING (h_T)
                pred, recon, h_T = self.model(s, d)
                
                # 1. Prediction Loss (Task)
                prev_flow = d[:, -1, 0].view(-1, 1)
                delta = torch.abs(y_true - prev_flow)
                weights = 1.0 + (shock_weight * delta)
                loss_p = (self.criterion_pred(pred, y_true) * weights).mean()
                
                # 2. Reconstruction Loss (Task)
                loss_r = self.criterion_recon(recon, d)
                
                # --- 3. GUARDRAIL: Geometric Regularization on h_T ---
                # A. Variance Loss (Prevent Collapse)
                # We want std of every dimension to be near 1.0
                std_h = torch.sqrt(h_T.var(dim=0) + 1e-4)
                loss_var = torch.mean(F.relu(1 - std_h))
                
                # B. Covariance Loss (Prevent High Correlation)
                # We want off-diagonal correlations to be 0
                h_centered = h_T - h_T.mean(dim=0)
                cov_matrix = (h_centered.T @ h_centered) / (h_T.size(0) - 1)
                loss_cov = self.off_diagonal(cov_matrix).pow(2).sum() / h_T.size(1)
                
                loss_reg = (std_weight * loss_var) + (cov_weight * loss_cov)
                
                # Total Loss
                loss = loss_p + (recon_weight * loss_r) + loss_reg
                
                loss.backward()
                self.optimizer.step()
                
                # Logging
                bs = s.size(0)
                ep_loss += loss.item() * bs
                ep_pred += loss_p.item() * bs
                ep_recon += loss_r.item() * bs
                ep_reg += loss_reg.item() * bs
                count += bs
            
            # Averages
            self.history['Loss'].append(ep_loss / count)
            self.history['Pred'].append(ep_pred / count)
            self.history['Recon'].append(ep_recon / count)
            self.history['Reg'].append(ep_reg / count)
            
            loop.set_postfix({
                "Pred": f"{ep_pred/count:.3f}", 
                "Reg": f"{ep_reg/count:.3f}"
            })
            
        return self.history

    def predict(self, X_static, X_dyn, batch_size=4096):
        self.model.eval()
        loader = self._make_loader(X_static, X_dyn, None, batch_size, shuffle=False)
        preds = []
        with torch.no_grad():
            for s, d, _ in loader:
                s, d = s.to(self.device), d.to(self.device)
                p, _, _ = self.model(s, d)
                preds.append(p.cpu().numpy())
        return np.vstack(preds).flatten()

    def get_embedding(self, X_static, X_dyn, batch_size=4096):
        self.model.eval()
        loader = self._make_loader(X_static, X_dyn, None, batch_size, shuffle=False)
        embs = []
        with torch.no_grad():
            for s, d, _ in loader:
                s, d = s.to(self.device), d.to(self.device)
                _, _, h = self.model(s, d)
                embs.append(h.cpu().numpy())
        return np.vstack(embs)

    def _make_loader(self, X_s, X_d, y, batch_size, shuffle):
        if not torch.is_tensor(X_s): X_s = torch.tensor(X_s, dtype=torch.float32)
        if not torch.is_tensor(X_d): X_d = torch.tensor(X_d, dtype=torch.float32)
        if y is not None:
            if not torch.is_tensor(y): y = torch.tensor(y, dtype=torch.float32)
            ds = TensorDataset(X_s, X_d, y)
        else:
            ds = TensorDataset(X_s, X_d, torch.zeros(X_s.size(0)))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
