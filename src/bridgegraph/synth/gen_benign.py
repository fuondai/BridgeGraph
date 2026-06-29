import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


MODES = ["lm", "bm", "ps", "rq", "if", "lc"]
BRIDGES = ["wormhole", "layerzero", "stargate", "hop", "multichain", "cbridge", "across", "uniswapx", "zkbridge"]


def _load_reference(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "hops" in payload and isinstance(payload["hops"], list):
        values = payload["hops"]
        return {
            "value_samples": [float(row.get("value", 1.0)) for row in values],
            "num_hops_samples": [int(row.get("num_hops", 2)) for row in values],
            "settlement_seconds_samples": [float(row.get("settlement_seconds", 120.0)) for row in values],
            "mode_probs": payload.get("mode_probs", {}),
            "bridge_probs": payload.get("bridge_probs", {}),
        }
    required = {"value_samples", "num_hops_samples", "settlement_seconds_samples"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"benign reference missing fields: {', '.join(sorted(missing))}")
    return payload


def _choice(rng: np.random.Generator, names: list[str], probs: dict) -> str:
    weights = np.array([float(probs.get(name, 1.0)) for name in names], dtype=np.float64)
    weights = weights / weights.sum()
    return str(rng.choice(names, p=weights))


def generate(reference: dict, num_trajectories: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = np.asarray(reference["value_samples"], dtype=np.float64)
    hops = np.asarray(reference["num_hops_samples"], dtype=np.int64)
    settlements = np.asarray(reference["settlement_seconds_samples"], dtype=np.float64)
    if len(values) == 0 or len(hops) == 0 or len(settlements) == 0:
        raise ValueError("reference distributions must be non-empty")

    rows = []
    start = pd.Timestamp("2023-01-01", tz="UTC").timestamp()
    end = pd.Timestamp("2026-02-28", tz="UTC").timestamp()
    for traj_idx in range(num_trajectories):
        num_hops = int(max(1, rng.choice(hops)))
        total_value = float(max(0.0, rng.choice(values)))
        timestamp = float(rng.uniform(start, end))
        route = []
        for hop_idx in range(num_hops):
            mode = _choice(rng, MODES, reference.get("mode_probs", {}))
            bridge = _choice(rng, BRIDGES, reference.get("bridge_probs", {}))
            delay = float(max(1.0, rng.choice(settlements)))
            route.append(
                {
                    "hop_id": hop_idx,
                    "timestamp": timestamp + hop_idx * delay,
                    "src_addr": f"benign_{traj_idx}_{hop_idx}_src",
                    "dst_addr": f"benign_{traj_idx}_{hop_idx}_dst",
                    "src_chain_id": int(rng.integers(0, 6)),
                    "dst_chain_id": int(rng.integers(0, 6)),
                    "value": total_value * float(rng.uniform(0.985, 1.0)),
                    "mode": mode,
                    "bridge": bridge,
                }
            )
        rows.append(
            {
                "traj_id": f"benign_{traj_idx}",
                "num_hops": num_hops,
                "start_timestamp": timestamp,
                "total_value": total_value,
                "hops": route,
            }
        )
    return pd.DataFrame(rows)


def validate_distribution(reference: dict, generated: pd.DataFrame, threshold: float) -> dict:
    generated_values = [float(hop["value"]) for route in generated["hops"] for hop in route]
    generated_hops = generated["num_hops"].astype(float).to_numpy()
    value_distance = float(wasserstein_distance(reference["value_samples"], generated_values))
    hop_distance = float(wasserstein_distance(reference["num_hops_samples"], generated_hops))
    report = {"value_wasserstein": value_distance, "hop_wasserstein": hop_distance, "threshold": threshold}
    if value_distance > threshold:
        raise ValueError(f"value Wasserstein distance {value_distance:.6g} exceeds {threshold:.6g}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-trajectories", type=int, required=True)
    parser.add_argument("--hop-distribution", required=True)
    parser.add_argument("--wasserstein-validate")
    parser.add_argument("--wasserstein-threshold", type=float, default=1e9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report")
    args = parser.parse_args()

    reference = _load_reference(args.hop_distribution)
    generated = generate(reference, args.num_trajectories, args.seed)
    report = {}
    if args.wasserstein_validate:
        report = validate_distribution(_load_reference(args.wasserstein_validate), generated, args.wasserstein_threshold)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    generated.to_parquet(out, index=False)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
