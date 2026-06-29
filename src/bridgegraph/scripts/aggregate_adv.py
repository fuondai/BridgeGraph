import argparse
import glob
import json

from bridgegraph.experiment import bootstrap_ci
from bridgegraph.scripts.common import write_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = []
    for pattern in args.inputs:
        for path in glob.glob(pattern):
            with open(path, "r", encoding="utf-8") as handle:
                rows.extend(json.load(handle)["rows"])
    out_rows = []
    for strategy in sorted({row["strategy"] for row in rows}):
        values = [row["macro_f1"] for row in rows if row["strategy"] == strategy]
        lower, upper = bootstrap_ci(values) if values else (0.0, 0.0)
        out_rows.append(
            {
                "strategy": strategy,
                "macro_f1_mean": sum(values) / len(values) if values else 0.0,
                "macro_f1_ci_low": lower,
                "macro_f1_ci_high": upper,
                "runs": len(values),
            }
        )
    write_csv(args.out, out_rows)


if __name__ == "__main__":
    main()
