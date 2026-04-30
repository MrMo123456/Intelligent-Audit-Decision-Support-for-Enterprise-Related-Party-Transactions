"""
Evaluation utilities for the KG-GNN audit risk classifier.

Reproduces metrics in Tables 8-9 of the manuscript and supports
multi-seed runs for confidence intervals.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix, classification_report)

from kg_gnn_model import KGGNN
from kg_construction import build_graph_snapshot
import pandas as pd


def all_metrics(probs, y, num_classes=3):
    preds = probs.argmax(axis=1)
    return dict(
        accuracy=accuracy_score(y, preds),
        precision=precision_score(y, preds, average='macro', zero_division=0),
        recall=recall_score(y, preds, average='macro', zero_division=0),
        f1=f1_score(y, preds, average='macro', zero_division=0),
        auc=roc_auc_score(np.eye(num_classes)[y], probs,
                          multi_class='ovr', average='macro'),
        ap=average_precision_score(np.eye(num_classes)[y], probs,
                                   average='macro'),
        confusion_matrix=confusion_matrix(y, preds).tolist(),
        report=classification_report(y, preds, output_dict=True,
                                     zero_division=0),
    )


def bootstrap_ci(values, alpha=0.05, n_boot=1000):
    rng = np.random.default_rng(0)
    boots = [rng.choice(values, len(values), replace=True).mean()
             for _ in range(n_boot)]
    return float(np.mean(values)), float(np.quantile(boots, alpha / 2)), \
           float(np.quantile(boots, 1 - alpha / 2))


def run_multi_seed(args, seeds=(11, 22, 33, 44, 55, 66, 77, 88, 99, 101)):
    """Aggregate metrics across multiple seeds (Table 9 in manuscript)."""
    from train import set_seed, load_temporal_snapshots
    accuracies, f1s = [], []

    target_dates = ['2023-03-31', '2023-06-30', '2023-09-30', '2023-12-31']
    snaps_cpu, nodes = load_temporal_snapshots(args.data_dir, target_dates)
    device = torch.device(args.device)
    snaps = [{k: v.to(device) for k, v in s.items()} for s in snaps_cpu]
    labels = torch.tensor(nodes['risk_label'].fillna(-1).to_numpy(),
                          dtype=torch.long, device=device)
    test_mask = torch.tensor(nodes['split'].eq('test').to_numpy(),
                             dtype=torch.bool, device=device)
    test_mask &= labels.ge(0)

    in_dim = snaps[0]['x'].shape[1]
    edge_dim = snaps[0]['edge_attr'].shape[1]
    num_relations = max(int(snaps[0]['edge_type'].max().item()) + 1, 8)

    for seed in seeds:
        set_seed(seed)
        model = KGGNN(in_dim=in_dim, edge_dim=edge_dim,
                      num_relations=num_relations).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                               weight_decay=args.weight_decay)
        for epoch in range(args.epochs):
            model.train()
            opt.zero_grad()
            logits, _ = model(snaps)
            train_mask = torch.tensor(nodes['split'].eq('train').to_numpy(),
                                      dtype=torch.bool, device=device)
            train_mask &= labels.ge(0)
            loss = F.cross_entropy(logits[train_mask], labels[train_mask])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits, _ = model(snaps)
            probs = F.softmax(logits[test_mask], dim=1).cpu().numpy()
            y = labels[test_mask].cpu().numpy()
            m = all_metrics(probs, y)
        accuracies.append(m['accuracy'])
        f1s.append(m['f1'])
        print(f'Seed {seed}: acc={m["accuracy"]:.4f} f1={m["f1"]:.4f}')

    print('\n=== Multi-seed summary ===')
    for name, vals in [('accuracy', accuracies), ('f1', f1s)]:
        mean, lo, hi = bootstrap_ci(vals)
        print(f"  {name}: {mean:.4f} (95% CI [{lo:.4f}, {hi:.4f}])")
    return accuracies, f1s


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', type=str, default='../data/sample')
    p.add_argument('--checkpoint', type=str, default=None)
    p.add_argument('--multi_seed', action='store_true')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=1e-5)
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    if args.multi_seed:
        run_multi_seed(args)
    else:
        print('Use --multi_seed for the Table 9 reproducibility experiment.')


if __name__ == '__main__':
    main()
