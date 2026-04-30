# KG-GNN for Enterprise Related-Party Transaction Audit

This archive contains the source code and an anonymized sample dataset
accompanying the manuscript:

> **Intelligent Audit Decision Support for Enterprise Related-Party
> Transactions Based on Knowledge Graph and Graph Neural Network**
> Hao R., Sun Y., *Scientific Reports* (under review).

The archive is provided as a Related file with the journal submission.

## Repository structure

```
KG_GNN_RPT_Audit/
├── code/
│   ├── kg_gnn_model.py        # KG-GNN architecture (Eq. 14-21)
│   ├── kg_construction.py     # Knowledge graph builder (Eq. 11-13)
│   ├── baselines.py           # GCN, GAT, GraphSAGE, R-GCN, HGT, DySAT, MLP, LR, RF, XGB
│   ├── decision_support.py    # Anomaly / path / hidden-relation algorithms (Eq. 22-26)
│   ├── train.py               # End-to-end training pipeline
│   └── evaluate.py            # Multi-seed evaluation (Tables 8-9)
├── data/
│   ├── generate_sample_dataset.py
│   └── sample/
│       ├── nodes.csv          # 2,100 anonymized nodes with 128-d features
│       └── edges.csv          # 4,227 typed temporal edges
├── docs/
│   └── reproducibility.md     # Step-by-step reproduction instructions
├── requirements.txt
└── LICENSE
```

## Sample vs. full dataset

The full dataset described in Section 4.1 of the manuscript contains
234,156 transactions across 15,847 enterprises and is sourced from
licensed regulatory and commercial databases. Due to data licensing and
commercial-confidentiality restrictions, the sample distributed here is
a **fully anonymized subset** that preserves the schema, relation
ontology, and statistical relationships needed to reproduce the
experimental pipeline.

Researchers wishing to apply the full pipeline to their own data only
need to ensure their files follow the column schema in `data/sample/`.

## Quick start

```bash
pip install -r requirements.txt
python data/generate_sample_dataset.py    # creates data/sample/{nodes,edges}.csv
python code/train.py --data_dir data/sample --epochs 100
python code/evaluate.py --multi_seed --epochs 50  # reproduces Table 9
```

## Reproducing the manuscript results

Detailed step-by-step instructions, including hyperparameter
configurations and expected runtime, are provided in
[`docs/reproducibility.md`](docs/reproducibility.md).

## Contact

For access requests beyond the anonymized sample provided here, or for
any technical questions about the implementation, please contact the
corresponding author at justineyao2025@163.com.

## License

Released under the MIT License (see `LICENSE`).
