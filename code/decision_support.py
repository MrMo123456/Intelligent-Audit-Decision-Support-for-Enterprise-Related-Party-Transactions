"""
Audit Decision Support Algorithms (Section 3.3 of the manuscript)

Includes:
  - Anomaly detection (Eq. 22)
  - Risk path tracking (Eq. 23) via attention-weighted DFS
  - Hidden related-party discovery (Eq. 24)
  - Recommendation severity scoring (Eq. 25)
  - Interpretability contribution (Eq. 26)
"""

import heapq
import numpy as np
import torch
import torch.nn.functional as F


# ---------- Eq. 22: Anomaly Detection ----------------------------------
def anomaly_score(price_dev, freq_dev, timing_dev, lambdas=(0.4, 0.3, 0.3)):
    """Compute compound anomaly score; lambdas must sum to 1."""
    l1, l2, l3 = lambdas
    return l1 * price_dev + l2 * freq_dev + l3 * timing_dev


def detect_anomalies(transactions_df, threshold=0.7):
    """Return DataFrame of transactions flagged as anomalous."""
    df = transactions_df.copy()
    df['anomaly'] = anomaly_score(
        df.get('price_deviation', 0).fillna(0),
        df.get('frequency_deviation', 0).fillna(0),
        df.get('timing_deviation', 0).fillna(0),
    )
    return df[df['anomaly'] >= threshold].sort_values('anomaly',
                                                      ascending=False)


# ---------- Eq. 23: Risk Path Tracking (attention-weighted DFS) --------
def risk_path_dfs(adj, attn, node_risk, source, max_depth=4, top_k=10):
    """Find top-k highest-risk paths starting from `source`.

    adj: dict node -> list of (neighbour, edge_id)
    attn: dict edge_id -> attention probability in [0,1]
    node_risk: dict node -> risk score in [0,1]
    Returns: list of (path_score, [nodes])
    """
    heap = []  # min-heap of (-score, path)
    stack = [(source, [source], 1.0, 1.0)]
    while stack:
        node, path, prob, acc_risk = stack.pop()
        if len(path) > 1:
            score = prob * acc_risk
            if len(heap) < top_k:
                heapq.heappush(heap, (score, list(path)))
            else:
                heapq.heappushpop(heap, (score, list(path)))
        if len(path) >= max_depth:
            continue
        for nbr, eid in adj.get(node, []):
            if nbr in path:
                continue
            stack.append((
                nbr, path + [nbr],
                prob * attn.get(eid, 0.5),
                acc_risk + node_risk.get(nbr, 0.0),
            ))
    return sorted(heap, key=lambda x: -x[0])


# ---------- Eq. 24: Hidden Relationship Discovery ----------------------
def hidden_relation_score(h_i, h_j, W_rel, b_rel=0.0):
    """Compute P(relation | e_i, e_j) = σ(h_iᵀ W_rel h_j + b_rel)."""
    return torch.sigmoid(h_i @ W_rel @ h_j + b_rel).item()


def find_hidden_relations(embeddings, W_rel, candidate_pairs,
                          threshold=0.85):
    """Flag entity pairs whose link probability exceeds threshold."""
    flagged = []
    W = W_rel
    for i, j in candidate_pairs:
        p = hidden_relation_score(embeddings[i], embeddings[j], W)
        if p >= threshold:
            flagged.append((i, j, p))
    return sorted(flagged, key=lambda x: -x[2])


# ---------- Eq. 25: Recommendation Severity ----------------------------
def severity_rank(recommendations):
    """Rank recommendations by severity = risk × confidence × impact."""
    scored = []
    for r in recommendations:
        sev = r['risk_level'] * r['confidence'] * r['impact_factor']
        scored.append({**r, 'severity': sev})
    return sorted(scored, key=lambda r: -r['severity'])


# ---------- Eq. 26: Interpretability Contribution ----------------------
def neighbor_contributions(alpha_ij, h_j, W_contrib, top_k=5):
    """Return (neighbour_idx, contribution) pairs ranked by contribution."""
    contribs = alpha_ij * (h_j @ W_contrib).abs().sum(dim=-1)
    values, indices = torch.topk(contribs, k=min(top_k, contribs.numel()))
    return list(zip(indices.tolist(), values.tolist()))


# ---------- Edge-removal fidelity check --------------------------------
def fidelity_drop(model, snapshots, target_idx, top_edges, mode='top'):
    """Compute prediction confidence drop after removing edges.

    mode='top'    -> remove the supplied top-attended edges
    mode='random' -> shuffle edges and remove the first len(top_edges)
    """
    with torch.no_grad():
        logits, _ = model(snapshots)
        base_conf = F.softmax(logits[target_idx], dim=-1).max().item()

    perturbed = []
    for s in snapshots:
        s2 = {k: v.clone() if torch.is_tensor(v) else v for k, v in s.items()}
        if mode == 'random':
            perm = torch.randperm(s2['edge_index'].shape[1])[:len(top_edges)]
            keep = torch.ones(s2['edge_index'].shape[1], dtype=torch.bool)
            keep[perm] = False
        else:
            keep = torch.ones(s2['edge_index'].shape[1], dtype=torch.bool)
            for e in top_edges:
                if e < keep.shape[0]:
                    keep[e] = False
        s2['edge_index'] = s2['edge_index'][:, keep]
        s2['edge_attr'] = s2['edge_attr'][keep]
        s2['edge_type'] = s2['edge_type'][keep]
        perturbed.append(s2)

    with torch.no_grad():
        logits, _ = model(perturbed)
        new_conf = F.softmax(logits[target_idx], dim=-1).max().item()

    return base_conf - new_conf
