import argparse

from bridgegraph.experiment import run_method
from bridgegraph.scripts.common import add_dataset_args, load_dataset, result_row, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_args(parser)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--pretrain-epochs", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    dataset = load_dataset(args)
    rows = []
    for method in ["bridgegraph", "hgt_no_bridge", "heuristic"]:
        result = run_method(
            dataset,
            method,
            seed=args.seed,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            pretrain_epochs=args.pretrain_epochs,
        )
        rows.extend(
            [
                result_row(args.seed, method, "train", result.train_metrics),
                result_row(args.seed, method, "val", result.val_metrics),
                result_row(args.seed, method, "test", result.metrics),
            ]
        )
    write_json(args.out, {"seed": args.seed, "rows": rows})


if __name__ == "__main__":
    main()
