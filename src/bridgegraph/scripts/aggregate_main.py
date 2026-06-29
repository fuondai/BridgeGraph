import argparse
import glob
import json

from bridgegraph.experiment import bootstrap_ci, paired_wilcoxon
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
    test = [row for row in rows if row["split"] == "test"]
    methods = sorted({row["method"] for row in test})
    aggregated = []
    for method in methods:
        values = [row["macro_f1"] for row in test if row["method"] == method]
        lower, upper = bootstrap_ci(values, n_resamples=10000) if values else (0.0, 0.0)
        aggregated.append(
            {
                "method": method,
                "macro_f1_mean": sum(values) / len(values) if values else 0.0,
                "macro_f1_ci_low": lower,
                "macro_f1_ci_high": upper,
                "runs": len(values),
            }
        )
    bridge = [row["macro_f1"] for row in test if row["method"] == "bridgegraph"]
    for row in aggregated:
        values = [item["macro_f1"] for item in test if item["method"] == row["method"]]
        row["wilcoxon_vs_bridgegraph"] = paired_wilcoxon(bridge, values)
    write_csv(args.out, aggregated)


if __name__ == "__main__":
    main()
