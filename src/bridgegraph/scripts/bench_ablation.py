import argparse

from bridgegraph.experiment import train_ablation
from bridgegraph.scripts.common import add_dataset_args, load_dataset, result_row, write_csv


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
        for ablation in ["full", "no-btmp", "no-ccte", "no-xccl", "alpha0", "alpha1"]:
            result = train_ablation(dataset, ablation, seed=seed, epochs=args.epochs, hidden_dim=args.hidden_dim)
            rows.append(result_row(seed, ablation, "test", result.metrics))
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
