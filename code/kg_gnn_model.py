"""
Knowledge Graph-Enhanced Graph Neural Network (KG-GNN) for
Enterprise Related-Party Transaction Audit Risk Prediction

Implementation accompanying the manuscript:
"Intelligent Audit Decision Support for Enterprise Related-Party
Transactions Based on Knowledge Graph and Graph Neural Network"

Author: Hao R., Sun Y.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class HeterogeneousAttention(MessagePassing):
    """Edge-feature aware multi-head heterogeneous attention layer.

    Implements Equations (14)-(16) of the manuscript.
    """

    def __init__(self, in_channels, out_channels, edge_dim,
                 num_relations, heads=8, dropout=0.1, negative_slope=0.2):
        super().__init__(aggr='add', node_dim=0)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.num_relations = num_relations
        self.dropout = dropout
        self.negative_slope = negative_slope

        # Linear projections for source/target nodes and edge features
        self.lin_src = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.lin_dst = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)

        # Relation-specific bias for relational heterogeneity
        self.rel_bias = nn.Parameter(torch.zeros(num_relations, heads))

        # Attention vector a (shared across relations, per-head)
        self.att = nn.Parameter(torch.empty(1, heads, 3 * out_channels))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_src.weight)
        nn.init.xavier_uniform_(self.lin_dst.weight)
        nn.init.xavier_uniform_(self.lin_edge.weight)
        nn.init.xavier_uniform_(self.att)
        nn.init.zeros_(self.rel_bias)

    def forward(self, x, edge_index, edge_attr, edge_type):
        H, C = self.heads, self.out_channels
        src = self.lin_src(x).view(-1, H, C)
        dst = self.lin_dst(x).view(-1, H, C)
        e = self.lin_edge(edge_attr).view(-1, H, C)
        out = self.propagate(edge_index, src=src, dst=dst,
                             edge_emb=e, edge_type=edge_type)
        return out.view(-1, H * C)

    def message(self, src_j, dst_i, edge_emb, edge_type, index, ptr, size_i):
        # Concatenate source, destination, and edge features
        x = torch.cat([src_j, dst_i, edge_emb], dim=-1)  # [E, H, 3C]
        alpha = (x * self.att).sum(dim=-1)  # [E, H]
        alpha = alpha + self.rel_bias[edge_type]  # relation-specific
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return src_j * alpha.unsqueeze(-1)


class TemporalFusion(nn.Module):
    """Snapshot-based temporal attention fusion (Equations 18-19)."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Parameter(torch.empty(hidden_dim, 1))
        nn.init.xavier_uniform_(self.v)

    def forward(self, h_seq):
        # h_seq: [N, T, D] node embeddings across T snapshots
        scores = torch.tanh(self.W(h_seq)) @ self.v  # [N, T, 1]
        beta = F.softmax(scores, dim=1)
        return (beta * h_seq).sum(dim=1), beta.squeeze(-1)


class KGGNN(nn.Module):
    """Full KG-GNN model: heterogeneous attention + temporal fusion + classifier."""

    def __init__(self, in_dim=128, hidden_dim=256, out_dim=128,
                 edge_dim=16, num_relations=8, num_classes=3,
                 num_layers=3, heads=8, dropout=0.3):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        # Stacked heterogeneous attention layers with skip connections
        self.attn_layers = nn.ModuleList()
        self.skip_layers = nn.ModuleList()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for i in range(num_layers):
            d_in, d_out = dims[i], dims[i + 1]
            self.attn_layers.append(
                HeterogeneousAttention(d_in, d_out // heads, edge_dim,
                                       num_relations, heads=heads,
                                       dropout=dropout)
            )
            self.skip_layers.append(nn.Linear(d_in, d_out))

        # Temporal attention-weighted fusion
        self.temporal = TemporalFusion(out_dim)

        # Risk classification head
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def encode_snapshot(self, x, edge_index, edge_attr, edge_type):
        h = x
        for attn, skip in zip(self.attn_layers, self.skip_layers):
            h_new = attn(h, edge_index, edge_attr, edge_type)
            h = F.elu(h_new + skip(h))
            h = F.dropout(h, p=self.dropout, training=self.training)
        return h

    def forward(self, snapshots):
        # snapshots: list of dicts with keys x, edge_index, edge_attr, edge_type
        h_list = [self.encode_snapshot(**s) for s in snapshots]
        h_stack = torch.stack(h_list, dim=1)  # [N, T, D]
        h_temp, attn_t = self.temporal(h_stack)
        logits = self.classifier(h_temp)
        return logits, attn_t


if __name__ == '__main__':
    # Smoke test on synthetic data
    torch.manual_seed(0)
    N, T, D, ED, R = 100, 4, 128, 16, 8
    snaps = []
    for _ in range(T):
        E = 300
        snaps.append(dict(
            x=torch.randn(N, D),
            edge_index=torch.randint(0, N, (2, E)),
            edge_attr=torch.randn(E, ED),
            edge_type=torch.randint(0, R, (E,)),
        ))
    model = KGGNN(in_dim=D, edge_dim=ED, num_relations=R)
    logits, _ = model(snaps)
    print('Logits shape:', logits.shape)
    print('Parameters:', sum(p.numel() for p in model.parameters()))
