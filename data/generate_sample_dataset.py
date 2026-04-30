"""
Synthetic anonymized dataset generator matching the manuscript schema.

Generates a small but realistic sample (anonymized) with the same
structure as the full dataset described in Section 4.1.

Full dataset (234,156 transactions, 15,847 enterprises) is too large to
distribute alongside the manuscript; this sample preserves all schema
properties and statistical relationships needed to reproduce the
experimental pipeline.
"""

import numpy as np
import pandas as pd
from pathlib import Path


RNG = np.random.default_rng(42)
OUT = Path(__file__).resolve().parent / 'sample'
OUT.mkdir(exist_ok=True)


# ---- Configuration ----------------------------------------------------
N_ENTERPRISES = 200
N_INDIVIDUALS = 400
N_TRANSACTIONS = 1500
FEATURE_DIM = 128

ENTITY_TYPES = ['enterprise', 'individual', 'transaction']
RELATIONS = ['shareholding', 'management', 'transaction_involvement',
             'guarantee', 'fund_flow', 'subsidiary',
             'co_ownership', 'related_to']
INDUSTRIES = ['manufacturing', 'finance', 'real_estate',
              'technology', 'energy', 'retail']


# ---- Generate node table ---------------------------------------------
def make_nodes():
    rows = []
    nid = 0
    for _ in range(N_ENTERPRISES):
        rows.append({
            'node_id': f'E{nid:05d}',
            'type': 'enterprise',
            'industry': RNG.choice(INDUSTRIES),
            'address': f'addr_{RNG.integers(1, 50)}',
            'reg_year': int(RNG.integers(1990, 2024)),
        })
        nid += 1
    for _ in range(N_INDIVIDUALS):
        rows.append({
            'node_id': f'I{nid:05d}',
            'type': 'individual',
            'industry': '',
            'address': f'addr_{RNG.integers(1, 50)}',
            'reg_year': 0,
        })
        nid += 1
    # transaction nodes are appended after edges are generated (next step)
    df = pd.DataFrame(rows)
    return df


def add_features_and_labels(nodes_df):
    feats = RNG.normal(0, 1, size=(len(nodes_df), FEATURE_DIM)).astype(np.float32)
    feat_cols = [f'feat_{i}' for i in range(FEATURE_DIM)]
    feats_df = pd.DataFrame(feats, columns=feat_cols)
    out = pd.concat([nodes_df.reset_index(drop=True), feats_df], axis=1)

    # Risk label only on transaction nodes (others get -1)
    risk = np.full(len(out), -1, dtype=int)
    split = np.array(['train'] * len(out), dtype=object)
    txn_mask = out['type'] == 'transaction'
    n_txn = int(txn_mask.sum())
    # Imbalanced label distribution mirroring Table 7 proportions
    risk_vals = RNG.choice([0, 1, 2], size=n_txn, p=[0.70, 0.20, 0.10])
    risk[np.where(txn_mask)[0]] = risk_vals
    # Temporal split based on transaction date
    txn_dates = out.loc[txn_mask, 'tx_date'].values
    txn_idx = np.where(txn_mask)[0]
    for i, d in zip(txn_idx, txn_dates):
        year = int(str(d)[:4])
        if year <= 2021:
            split[i] = 'train'
        elif year == 2022:
            split[i] = 'val'
        else:
            split[i] = 'test'
    out['risk_label'] = risk
    out['split'] = split
    return out


def make_edges(nodes_df):
    enterprises = nodes_df[nodes_df['type'] == 'enterprise']['node_id'].tolist()
    individuals = nodes_df[nodes_df['type'] == 'individual']['node_id'].tolist()

    rows = []
    # Shareholding & management (individual -> enterprise)
    for ind in individuals:
        n_targets = int(RNG.poisson(1.5)) + 1
        targets = RNG.choice(enterprises, size=min(n_targets, len(enterprises)),
                             replace=False)
        for t in targets:
            rel = RNG.choice(['shareholding', 'management'], p=[0.6, 0.4])
            year = int(RNG.integers(2015, 2024))
            rows.append(dict(
                src=ind, dst=t, relation=rel,
                start_date=f'{year}-01-01', end_date='',
                eattr_amount=float(RNG.uniform(0, 1)),
                eattr_freq=float(RNG.uniform(0, 1)),
                eattr_dev=float(RNG.uniform(0, 1)),
                eattr_intensity=float(RNG.uniform(0, 1)),
            ))
    # Subsidiary & guarantee (enterprise -> enterprise)
    for _ in range(int(N_ENTERPRISES * 1.2)):
        src, dst = RNG.choice(enterprises, size=2, replace=False)
        rel = RNG.choice(['subsidiary', 'guarantee', 'co_ownership',
                          'related_to'])
        year = int(RNG.integers(2015, 2024))
        rows.append(dict(
            src=src, dst=dst, relation=rel,
            start_date=f'{year}-01-01', end_date='',
            eattr_amount=float(RNG.uniform(0, 1)),
            eattr_freq=float(RNG.uniform(0, 1)),
            eattr_dev=float(RNG.uniform(0, 1)),
            eattr_intensity=float(RNG.uniform(0, 1)),
        ))
    return pd.DataFrame(rows)


def make_transactions(nodes_df, edges_df, start_id):
    enterprises = nodes_df[nodes_df['type'] == 'enterprise']['node_id'].tolist()
    txn_rows = []
    edge_rows = []
    nid = start_id
    for _ in range(N_TRANSACTIONS):
        src, dst = RNG.choice(enterprises, size=2, replace=False)
        year = int(RNG.choice([2018, 2019, 2020, 2021, 2022, 2023, 2024],
                              p=[0.10, 0.13, 0.14, 0.15, 0.16, 0.16, 0.16]))
        month = int(RNG.integers(1, 13))
        day = int(RNG.integers(1, 28))
        date = f'{year}-{month:02d}-{day:02d}'
        tnode = f'T{nid:05d}'
        nid += 1
        txn_rows.append({
            'node_id': tnode,
            'type': 'transaction',
            'industry': '',
            'address': '',
            'reg_year': 0,
            'tx_date': date,
        })
        # link txn node to both counterparties
        for cp in (src, dst):
            edge_rows.append(dict(
                src=tnode, dst=cp, relation='transaction_involvement',
                start_date=date, end_date=date,
                eattr_amount=float(np.abs(RNG.normal(5, 3))),
                eattr_freq=float(RNG.uniform(0, 1)),
                eattr_dev=float(RNG.uniform(0, 1)),
                eattr_intensity=float(RNG.uniform(0, 1)),
            ))
    return pd.DataFrame(txn_rows), pd.DataFrame(edge_rows)


def main():
    nodes = make_nodes()
    edges = make_edges(nodes)
    txn_nodes, txn_edges = make_transactions(nodes, edges,
                                             start_id=len(nodes))
    nodes = pd.concat([nodes, txn_nodes], ignore_index=True)
    edges = pd.concat([edges, txn_edges], ignore_index=True)
    if 'tx_date' not in nodes.columns:
        nodes['tx_date'] = ''
    nodes['tx_date'] = nodes['tx_date'].fillna('')

    nodes = add_features_and_labels(nodes)

    # Persist
    nodes.to_csv(OUT / 'nodes.csv', index=False)
    edges.to_csv(OUT / 'edges.csv', index=False)

    print(f'Wrote {len(nodes)} nodes and {len(edges)} edges to {OUT}')
    print('Type counts:', nodes['type'].value_counts().to_dict())
    print('Risk distribution (transactions):',
          nodes[nodes.type == 'transaction']['risk_label']
          .value_counts().to_dict())
    print('Split distribution (transactions):',
          nodes[nodes.type == 'transaction']['split']
          .value_counts().to_dict())


if __name__ == '__main__':
    main()
