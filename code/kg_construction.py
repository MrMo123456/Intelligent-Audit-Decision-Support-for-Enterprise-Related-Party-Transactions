"""
Knowledge Graph Construction for RPT Audit

Implements the pipeline described in Section 3.1 of the manuscript:
- Multi-source data ingestion
- Entity resolution with name/attribute/structural similarity (Eq. 11-12)
- Temporal edge validity tracking (Eq. 13)
- Storage as PyTorch Geometric data
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from rapidfuzz import fuzz
from collections import defaultdict


# --- Ontology -----------------------------------------------------------
ENTITY_TYPES = ['enterprise', 'individual', 'transaction',
                'shareholder', 'executive', 'subsidiary',
                'guarantee', 'fund_flow']

RELATION_TYPES = ['shareholding', 'management', 'transaction_involvement',
                  'guarantee', 'fund_flow', 'subsidiary',
                  'co_ownership', 'related_to']
REL_TO_ID = {r: i for i, r in enumerate(RELATION_TYPES)}


# --- Entity Resolution --------------------------------------------------
def name_similarity(a: str, b: str) -> float:
    """Normalised string similarity in [0, 1] (Eq. 11 - Sim_name)."""
    return fuzz.token_set_ratio(a or '', b or '') / 100.0


def attr_similarity(a: dict, b: dict, keys=('industry', 'address')) -> float:
    """Attribute consistency over selected keys (Eq. 11 - Sim_attr)."""
    if not a or not b:
        return 0.0
    matches = sum(1 for k in keys if a.get(k) and a.get(k) == b.get(k))
    return matches / len(keys)


def struct_similarity(neigh_a: set, neigh_b: set) -> float:
    """Jaccard overlap of neighbours (Eq. 11 - Sim_struct)."""
    if not neigh_a or not neigh_b:
        return 0.0
    inter = len(neigh_a & neigh_b)
    union = len(neigh_a | neigh_b)
    return inter / union if union else 0.0


def resolve_entities(entities, neighbours,
                     w=(0.5, 0.3, 0.2), threshold=0.85):
    """Merge entities exceeding similarity threshold (Eq. 12).

    entities: list of (id, name, attr_dict)
    neighbours: dict id -> set of neighbour ids
    Returns: dict mapping id -> canonical id
    """
    canonical = {e[0]: e[0] for e in entities}
    for i, (id_i, name_i, attr_i) in enumerate(entities):
        for id_j, name_j, attr_j in entities[i + 1:]:
            if canonical[id_j] != id_j:
                continue
            sim = (w[0] * name_similarity(name_i, name_j)
                   + w[1] * attr_similarity(attr_i, attr_j)
                   + w[2] * struct_similarity(neighbours.get(id_i, set()),
                                              neighbours.get(id_j, set())))
            if sim >= threshold:
                canonical[id_j] = canonical[id_i]
    return canonical


# --- Temporal Edge Filtering --------------------------------------------
def filter_edges_by_date(edges_df: pd.DataFrame,
                         target_date: str) -> pd.DataFrame:
    """Implements Eq. 13 -- only edges valid at target_date are kept."""
    td = pd.to_datetime(target_date)
    start = pd.to_datetime(edges_df['start_date'])
    end = pd.to_datetime(edges_df['end_date']).fillna(pd.Timestamp.max)
    return edges_df[(start <= td) & (end >= td)].copy()


# --- Build PyG-compatible data dictionary -------------------------------
def build_graph_snapshot(nodes_df: pd.DataFrame,
                         edges_df: pd.DataFrame,
                         feature_cols=None):
    """Convert dataframes to dict suitable for `KGGNN`."""
    import torch

    feature_cols = feature_cols or [c for c in nodes_df.columns
                                    if c.startswith('feat_')]
    node_id_to_idx = {n: i for i, n in enumerate(nodes_df['node_id'])}

    src = edges_df['src'].map(node_id_to_idx).to_numpy()
    dst = edges_df['dst'].map(node_id_to_idx).to_numpy()
    edge_index = torch.from_numpy(np.stack([src, dst])).long()

    edge_type = torch.tensor(
        edges_df['relation'].map(REL_TO_ID).to_numpy(), dtype=torch.long
    )

    edge_attr_cols = [c for c in edges_df.columns if c.startswith('eattr_')]
    edge_attr = torch.tensor(
        edges_df[edge_attr_cols].fillna(0.0).to_numpy(), dtype=torch.float32
    )

    x = torch.tensor(
        nodes_df[feature_cols].fillna(0.0).to_numpy(), dtype=torch.float32
    )
    return dict(x=x, edge_index=edge_index,
                edge_attr=edge_attr, edge_type=edge_type)


if __name__ == '__main__':
    sample_dir = Path(__file__).resolve().parent.parent / 'data' / 'sample'
    nodes = pd.read_csv(sample_dir / 'nodes.csv')
    edges = pd.read_csv(sample_dir / 'edges.csv')
    snap = build_graph_snapshot(nodes, edges)
    print('Snapshot prepared:',
          {k: tuple(v.shape) for k, v in snap.items()})
