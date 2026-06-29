import argparse
from pathlib import Path

import pandas as pd


def build_negative_pool(
    source: pd.DataFrame,
    anomaly_count: int,
    target_ratio: int,
    temporal_window: str,
    seed: int,
    allow_smaller: bool,
) -> pd.DataFrame:
    start_s, end_s = temporal_window.split(":", 1)
    timestamps = pd.to_datetime(source["timestamp"], utc=True)
    mask = (timestamps >= pd.Timestamp(start_s, tz="UTC")) & (timestamps <= pd.Timestamp(end_s, tz="UTC"))
    pool = source.loc[mask].copy()
    if "is_anomalous" in pool.columns:
        pool = pool[~pool["is_anomalous"].astype(bool)]
    target = int(anomaly_count) * int(target_ratio)
    if target <= 0:
        raise ValueError("target negative-pool size must be positive")
    if len(pool) < target and not allow_smaller:
        raise ValueError(f"negative source has {len(pool)} rows, below required target {target}")
    size = min(len(pool), target)
    if size == 0:
        raise ValueError("negative source produced an empty pool")
    return pool.sample(n=size, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-parquet", required=True)
    parser.add_argument("--anomaly-count", type=int, required=True)
    parser.add_argument("--target-ratio", type=int, required=True)
    parser.add_argument("--temporal-window", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-smaller", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    frame = build_negative_pool(
        pd.read_parquet(args.source_parquet),
        args.anomaly_count,
        args.target_ratio,
        args.temporal_window,
        args.seed,
        args.allow_smaller,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)


if __name__ == "__main__":
    main()
