import argparse

from bridgegraph.experiment import train_torch_method
from bridgegraph.scripts.common import add_dataset_args, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_args(parser)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    dataset = load_dataset(args)
    best = None
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        result = train_torch_method(
            dataset,
            "bridgegraph",
            seed=args.seed,
            epochs=args.epochs,
            alpha_override=alpha,
            learn_alpha=False,
        )
        score = result.val_metrics["macro_f1"]
        if best is None or score > best[1]:
            best = (alpha, score)
    if best is None:
        raise ValueError("alpha tuning produced no candidates")
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(f"alpha={best[0]}\nval_macro_f1={best[1]}\n")


if __name__ == "__main__":
    main()
