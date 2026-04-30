"""
Training script for KG-GNN audit risk classifier.

Reproduces results in Section 4.2 of the manuscript.
Uses temporal splitting: train (2018-2021), val (2022), test (2023-2024).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score)

from kg_gnn_model import KGGNN
from kg_construction import build_graph_snapshot, filter_edges_by_date
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', type=str, default='../data/sample')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=1e-5)
    p.add_argument('--hidden_dim', type=int, default=256)
    p.add_argument('--out_dim', type=int, default=128)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--layers', type=int, default=3)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output_dir', type=str, default='./outputs')
    return p.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(logits, labels, num_classes=3):
    probs = F.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    y = labels.cpu().numpy()
    metrics = dict(
        accuracy=accuracy_score(y, preds),
        precision=precision_score(y, preds, average='macro', zero_division=0),
        recall=recall_score(y, preds, average='macro', zero_division=0),
        f1=f1_score(y, preds, average='macro', zero_division=0),
    )
    try:
        y_oh = np.eye(num_classes)[y]
        metrics['auc'] = roc_auc_score(y_oh, probs, multi_class='ovr',
                                       average='macro')
        metrics['ap'] = average_precision_score(y_oh, probs, average='macro')
    except ValueError:
        metrics['auc'] = float('nan')
        metrics['ap'] = float('nan')
    return metrics


def load_temporal_snapshots(data_dir, target_dates):
    nodes = pd.read_csv(Path(data_dir) / 'nodes.csv')
    edges = pd.read_csv(Path(data_dir) / 'edges.csv')
    snaps = []
    for d in target_dates:
        valid = filter_edges_by_date(edges, d)
        snaps.append(build_graph_snapshot(nodes, valid))
    return snaps, nodes


def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # Quarterly snapshots from 2023 used for temporal fusion
    target_dates = ['2023-03-31', '2023-06-30', '2023-09-30', '2023-12-31']
    snaps, nodes = load_temporal_snapshots(args.data_dir, target_dates)
    snaps = [{k: v.to(device) for k, v in s.items()} for s in snaps]

    labels = torch.tensor(nodes['risk_label'].fillna(-1).to_numpy(),
                          dtype=torch.long, device=device)
    train_mask = torch.tensor(nodes['split'].eq('train').to_numpy(),
                              dtype=torch.bool, device=device)
    val_mask = torch.tensor(nodes['split'].eq('val').to_numpy(),
                            dtype=torch.bool, device=device)
    test_mask = torch.tensor(nodes['split'].eq('test').to_numpy(),
                             dtype=torch.bool, device=device)
    train_mask &= labels.ge(0)
    val_mask &= labels.ge(0)
    test_mask &= labels.ge(0)

    in_dim = snaps[0]['x'].shape[1]
    edge_dim = snaps[0]['edge_attr'].shape[1]
    num_relations = int(snaps[0]['edge_type'].max().item()) + 1

    model = KGGNN(in_dim=in_dim, hidden_dim=args.hidden_dim,
                  out_dim=args.out_dim, edge_dim=edge_dim,
                  num_relations=max(num_relations, 8),
                  num_layers=args.layers, heads=args.heads,
                  dropout=args.dropout).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr,
                             weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ExponentialLR(optim, gamma=0.97)

    best_f1 = -1
    best_state = None
    bad_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optim.zero_grad()
        logits, _ = model(snaps)
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optim.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits, _ = model(snaps)
            val_metrics = evaluate(logits[val_mask], labels[val_mask])

        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | loss={loss.item():.4f} "
                  f"| val_f1={val_metrics['f1']:.4f} "
                  f"| val_acc={val_metrics['accuracy']:.4f}")

        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    # Restore best model and run final test evaluation
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits, _ = model(snaps)
        test_metrics = evaluate(logits[test_mask], labels[test_mask])
    print('\n=== Test metrics ===')
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    with open(out_dir / 'test_metrics.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)
    torch.save(model.state_dict(), out_dir / 'kg_gnn_best.pt')


if __name__ == '__main__':
    main()
