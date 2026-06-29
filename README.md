# BridgeGraph

BridgeGraph is an anonymized research implementation of bridge-typed heterogeneous graph learning for cross-chain anomaly detection.

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Verify

```bash
make verify
```

## Run

Provide audited provenance, benign-reference, and negative-pool inputs, then run:

```bash
make validate-provenance POSTMORTEMS=data/private/postmortems.yaml
make data POSTMORTEMS=data/private/postmortems.yaml \
  BENIGN_REFERENCE=data/private/benign_reference.json \
  NEGATIVE_SOURCE=data/private/negative_candidates.parquet
make bench-all EPOCHS=50 MAX_NODES=0
```

`MAX_NODES=0` disables graph subsampling for cloud-scale runs. The repository intentionally excludes private datasets, generated benchmark outputs, and manuscript files.

## Components

- `bridgegraph.models`: bridge-typed message passing, temporal encoding, contrastive loss, and classifier.
- `bridgegraph.data`: strict temporal loading and corpus builders.
- `bridgegraph.provenance`: independent-source validation.
- `bridgegraph.scripts`: benchmark and aggregation entry points.
