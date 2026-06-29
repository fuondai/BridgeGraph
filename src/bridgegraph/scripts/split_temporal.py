import argparse
from pathlib import Path

import pandas as pd


def split_temporal(frame: pd.DataFrame, train_end: str, val_end: str) -> pd.DataFrame:
    out = frame.copy()
    timestamp = pd.to_datetime(out["timestamp"], utc=True)
    train_cutoff = pd.Timestamp(train_end, tz="UTC")
    val_cutoff = pd.Timestamp(val_end, tz="UTC")
    out["split"] = "test"
    out.loc[timestamp <= train_cutoff, "split"] = "train"
    out.loc[(timestamp > train_cutoff) & (timestamp <= val_cutoff), "split"] = "val"
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--train-end", default="2024-06-30")
    parser.add_argument("--val-end", default="2024-12-31")
    args = parser.parse_args()

    frame = split_temporal(pd.read_parquet(args.input), args.train_end, args.val_end)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        part = frame[frame["split"].eq(split)]
        if part.empty:
            raise ValueError(f"{split} split is empty after temporal splitting")
        part.to_parquet(out_dir / f"{split}.parquet", index=False)


if __name__ == "__main__":
    main()
