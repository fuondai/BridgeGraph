import argparse

import torch

from bridgegraph.experiment import classification_metrics, train_torch_method
from bridgegraph.scripts.common import add_dataset_args, load_dataset, write_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_args(parser)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=256)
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
            logits = model(
                dataset.node_features,
                dataset.edge_index,
                dataset.edge_type,
                dataset.edge_bridge,
                dataset.timestamps,
                dataset.chain_ids,
            )
            preds = logits.argmax(dim=1)
        categories = sorted({dataset.categories[idx] for idx, flag in enumerate(dataset.test_mask.tolist()) if flag})
        for category in categories:
            mask = torch.tensor(
                [flag and dataset.categories[idx] == category for idx, flag in enumerate(dataset.test_mask.tolist())],
                dtype=torch.bool,
            )
            if mask.any():
                row = {"seed": seed, "category": category}
                row.update(classification_metrics(preds[mask].numpy(), dataset.labels[mask].numpy()))
                rows.append(row)
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
