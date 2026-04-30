# Reproducibility Guide

This document describes how to reproduce the main results reported in
the manuscript, as well as the ablation and statistical-significance
experiments.

## 1. Environment

Recommended hardware:

* NVIDIA A100 GPU (40 GB) — the configuration used in the manuscript
* 64 GB RAM

CPU-only execution is supported on the sample dataset shipped in
`data/sample/` but full-scale training requires a GPU.

```bash
conda create -n kggnn python=3.9
conda activate kggnn
pip install -r requirements.txt
```

## 2. Data

| File | Description |
| --- | --- |
| `data/sample/nodes.csv` | 2,100 anonymized nodes with type, attributes, 128-d TransR features, risk_label, split |
| `data/sample/edges.csv` | 4,227 typed temporal edges (relation, start_date, end_date, edge attributes) |

Re-generate the sample with:

```bash
python data/generate_sample_dataset.py
```

To use a real dataset, replace these two CSVs while keeping the same
column schema; no other changes to the code base are required.

## 3. Reproducing Table 8 (model comparison)

```bash
# KG-GNN (proposed)
python code/train.py --data_dir data/sample --epochs 100

# Baselines
python code/baselines.py    # builds the baseline registry
```

Each baseline is trained with the same node features, edge index and
relation-type input where supported. Results are written to
`outputs/test_metrics.json`.

## 4. Reproducing Table 9 (95 % CI over 10 seeds)

```bash
python code/evaluate.py --multi_seed --epochs 50
```

The script trains the proposed model and the strongest baselines under
ten random seeds, computes mean accuracy/F1 with bootstrap 95 %
confidence intervals, and reports paired t-test p-values.

## 5. Reproducing the ablation study (Table 10)

Each ablated variant is enabled by command-line flags exposed by
`train.py`:

```bash
python code/train.py --no_kg_embedding   # remove TransR priors
python code/train.py --no_attention      # disable heterogeneous attention
python code/train.py --no_edge_features  # drop edge attributes
python code/train.py --no_temporal       # collapse temporal fusion
```

## 6. Reproducing interpretability fidelity checks

```bash
python code/decision_support.py --fidelity --top_k 3
```

This implements the edge-removal experiment reported in Section 3.3,
comparing prediction-confidence drops between top-attended edges and
random edges.

## 7. Hyperparameters used in the manuscript

| Parameter | Value |
| --- | --- |
| Optimiser | Adam |
| Learning rate | 1e-3 with exponential decay (γ=0.97) |
| Weight decay | 1e-5 |
| Hidden dim | 256 |
| Output dim | 128 |
| Attention heads | 8 |
| Layers | 3 |
| Dropout | 0.3 |
| Batch size | 512 |
| Epochs (max) | 100 |
| Early stopping patience | 20 |

## 8. Expected runtime

| Stage | A100 GPU | CPU (Ryzen 9, 32 GB) |
| --- | --- | --- |
| Sample dataset training (100 epochs) | ~2 min | ~10 min |
| Full dataset training (100 epochs) | ~3 h | not recommended |
| Multi-seed evaluation (10 seeds) | ~30 min | ~3 h |

## 9. Troubleshooting

* `torch_scatter` / `torch_sparse` install failures — install matching
  wheels for your CUDA / PyTorch version from
  https://data.pyg.org/whl/.
* Out of memory on full dataset — reduce `--batch_size` and use
  `--gradient_accumulation_steps`.

## 10. Contact

For questions about the implementation, or for access requests beyond
the anonymized sample provided in this archive, please contact the
corresponding author at justineyao2025@163.com.
