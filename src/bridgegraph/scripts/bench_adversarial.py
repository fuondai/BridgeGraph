import argparse

import pandas as pd
import torch

from bridgegraph.experiment import classification_metrics, train_torch_method
from bridgegraph.scripts.common import add_dataset_args, load_dataset, write_json


def perturb_dataset(dataset, strategy: str):
    frame = dataset.frame.copy()
    test_anomaly = frame["split"].eq("test") & frame["is_anomalous"].astype(bool)
    if strategy in {"rapid", "combined"}:
        frame.loc[test_anomaly, "timestamp"] = frame.loc[test_anomaly, "timestamp"] + 45.0
    if strategy in {"intent", "combined"}:
        frame.loc[test_anomaly, "mode_id"] = 5
    if strategy in {"mixer", "combined"}:
        frame.loc[test_anomaly, ["degree", "in_degree", "out_degree"]] = 1
    if strategy == "poisoning":
        train_benign = frame["split"].eq("train") & ~frame["is_anomalous"].astype(bool)
        poisoned = frame.loc[train_benign].head(max(1, int(train_benign.sum() * 0.01))).copy()
        if not poisoned.empty:
            poisoned["mode_id"] = 4
            poisoned["bridge_id"] = 2
            frame = frame.drop(index=poisoned.index).reset_index(drop=True)
            frame = frame.reset_index(drop=True)
    dataset.frame = frame.reset_index(drop=True)
    dataset.timestamps = torch.tensor(dataset.frame["timestamp"].astype("float64").to_numpy(), dtype=torch.float32)
    dataset.chain_ids = torch.tensor(dataset.frame["chain_id"].astype(int).to_numpy(), dtype=torch.long)
    dataset.node_features = dataset._build_features(dataset.frame)
    dataset.edge_index, dataset.edge_type, dataset.edge_bridge = dataset._build_graph(dataset.frame, benign_edges=pd.DataFrame())
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_args(parser)
    parser.add_argument("--strategy", required=True, choices=["rapid", "intent", "mixer", "poisoning", "combined"])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = []
    for seed in range(1, args.seeds + 1):
        train_dataset = load_dataset(args, seed=seed)
        result = train_torch_method(train_dataset, "bridgegraph", seed=seed, epochs=args.epochs, hidden_dim=args.hidden_dim)
        if result.model is None:
            raise ValueError("bridgegraph training did not return a model")
        eval_dataset = perturb_dataset(load_dataset(args, seed=seed), args.strategy)
        result.model.eval()
        with torch.no_grad():
            preds = result.model(
                eval_dataset.node_features,
                eval_dataset.edge_index,
                eval_dataset.edge_type,
                eval_dataset.edge_bridge,
                eval_dataset.timestamps,
                eval_dataset.chain_ids,
            ).argmax(dim=1)
        metrics = classification_metrics(preds[eval_dataset.test_mask].numpy(), eval_dataset.labels[eval_dataset.test_mask].numpy())
        rows.append({"seed": seed, "strategy": args.strategy, **metrics})
    write_json(args.out, {"strategy": args.strategy, "rows": rows})


if __name__ == "__main__":
    main()
