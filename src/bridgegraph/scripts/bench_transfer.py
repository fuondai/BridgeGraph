import argparse

import torch

from bridgegraph.experiment import classification_metrics, train_torch_method
from bridgegraph.scripts.common import add_dataset_args, load_dataset, write_csv


TARGETS = {
    "eth_bsc": {0, 1},
    "polygon_arb": {2, 3},
    "avax_bsc": {4, 1},
    "evm_solana": {0, 1, 2, 3, 4, 5},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_args(parser)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--source", required=True)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = []
    for seed in range(1, args.seeds + 1):
        dataset = load_dataset(args, seed=seed)
        result = train_torch_method(dataset, "bridgegraph", seed=seed, epochs=args.epochs, hidden_dim=args.hidden_dim)
        model = result.model
        if model is None:
            raise ValueError("bridgegraph training did not return a model")
        model.eval()
        with torch.no_grad():
            preds = model(
                dataset.node_features,
                dataset.edge_index,
                dataset.edge_type,
                dataset.edge_bridge,
                dataset.timestamps,
                dataset.chain_ids,
            ).argmax(dim=1)
        for target in args.targets.split(","):
            chains = TARGETS.get(target)
            if chains is None:
                raise ValueError(f"unknown transfer target: {target}")
            chain_mask = torch.tensor([int(chain) in chains for chain in dataset.chain_ids.tolist()], dtype=torch.bool)
            mask = dataset.test_mask & chain_mask
            if mask.any():
                row = {"seed": seed, "source": args.source, "target": target}
                row.update(classification_metrics(preds[mask].numpy(), dataset.labels[mask].numpy()))
                rows.append(row)
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
