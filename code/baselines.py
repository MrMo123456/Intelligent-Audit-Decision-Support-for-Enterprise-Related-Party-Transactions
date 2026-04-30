"""
Baseline models reported in Table 8 of the manuscript.

Includes:
  - Classical ML: Logistic Regression, Random Forest, XGBoost
  - Neural: MLP (with optional graph features)
  - GNN: GCN, GAT, GraphSAGE, R-GCN, HGT, DySAT (PyG implementations)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (GCNConv, GATConv, SAGEConv,
                                RGCNConv, HGTConv)


# --- Classical ML wrappers ---------------------------------------------
def build_logistic_regression(C=1.0, max_iter=1000):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=max_iter,
                              multi_class='multinomial',
                              solver='lbfgs')


def build_random_forest(n_estimators=200, max_depth=None, n_jobs=-1):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=n_estimators,
                                  max_depth=max_depth, n_jobs=n_jobs,
                                  random_state=42)


def build_xgboost(num_class=3):
    from xgboost import XGBClassifier
    return XGBClassifier(objective='multi:softprob',
                         num_class=num_class,
                         n_estimators=300,
                         max_depth=6,
                         learning_rate=0.1,
                         subsample=0.8,
                         colsample_bytree=0.8,
                         random_state=42,
                         use_label_encoder=False,
                         eval_metric='mlogloss')


# --- MLP ---------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, hidden=128, out_dim=3, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim)
        )

    def forward(self, x):
        return self.net(x)


# --- GNN baselines (PyG) -----------------------------------------------
class GCNBaseline(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList()
        dims = [in_dim] + [hidden] * (num_layers - 1) + [out_dim]
        for i in range(num_layers):
            self.layers.append(GCNConv(dims[i], dims[i + 1]))
        self.dropout = dropout

    def forward(self, x, edge_index, **kwargs):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GATBaseline(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, heads=8, dropout=0.3):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden * heads, out_dim, heads=1,
                             concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index, **kwargs):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class GraphSAGEBaseline(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList()
        dims = [in_dim] + [hidden] * (num_layers - 1) + [out_dim]
        for i in range(num_layers):
            self.layers.append(SAGEConv(dims[i], dims[i + 1]))
        self.dropout = dropout

    def forward(self, x, edge_index, **kwargs):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class RGCNBaseline(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, num_relations,
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList()
        dims = [in_dim] + [hidden] * (num_layers - 1) + [out_dim]
        for i in range(num_layers):
            self.layers.append(RGCNConv(dims[i], dims[i + 1], num_relations))
        self.dropout = dropout

    def forward(self, x, edge_index, edge_type, **kwargs):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index, edge_type)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class HGTBaseline(nn.Module):
    """HGT requires HeteroData; this is a single-type fallback wrapper."""

    def __init__(self, in_dim, hidden, out_dim, metadata, heads=4,
                 num_layers=2):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([
            HGTConv(hidden, hidden, metadata, heads=heads)
            for _ in range(num_layers)
        ])
        self.lin_out = nn.Linear(hidden, out_dim)

    def forward(self, x_dict, edge_index_dict, **kwargs):
        x_dict = {k: F.relu(self.lin_in(v)) for k, v in x_dict.items()}
        for layer in self.layers:
            x_dict = layer(x_dict, edge_index_dict)
        return {k: self.lin_out(v) for k, v in x_dict.items()}


class DySATBaseline(nn.Module):
    """Simplified DySAT: per-snapshot GAT followed by temporal self-attention."""

    def __init__(self, in_dim, hidden, out_dim, heads=4, dropout=0.3):
        super().__init__()
        self.spatial = GATConv(in_dim, hidden, heads=heads, dropout=dropout)
        self.proj = nn.Linear(hidden * heads, out_dim)
        self.temporal_attn = nn.MultiheadAttention(out_dim, num_heads=4,
                                                   batch_first=True)
        self.dropout = dropout

    def forward(self, snapshots):
        h_t = []
        for s in snapshots:
            h = F.elu(self.spatial(s['x'], s['edge_index']))
            h = self.proj(h)
            h_t.append(h)
        H = torch.stack(h_t, dim=1)  # [N, T, D]
        out, _ = self.temporal_attn(H, H, H)
        return out.mean(dim=1)
