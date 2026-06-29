import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from bridgegraph.data.dataset import BridgeGraphDataset


def add_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--benign", required=True)
    parser.add_argument("--negpool", required=True)
    parser.add_argument("--max-nodes", type=int, default=0)


def load_dataset(args: argparse.Namespace, seed: int | None = None) -> BridgeGraphDataset:
    return BridgeGraphDataset(
        anomaly_path=args.train,
        val_path=args.val,
        test_path=args.test,
        benign_path=args.benign,
        negpool_path=args.negpool,
        max_nodes=args.max_nodes,
        seed=args.seed if seed is None and hasattr(args, "seed") else (42 if seed is None else seed),
    )


def write_json(path: str | Path, payload: dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: str | Path, rows: Iterable[dict]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows)).to_csv(out, index=False)


def result_row(seed: int, method: str, split: str, metrics: dict) -> dict:
    row = {"seed": seed, "method": method, "split": split}
    row.update(metrics)
    return row
