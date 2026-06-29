import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bridgegraph.data.dataset import BridgeGraphDataset
from bridgegraph.experiment import run_method
from bridgegraph.models.core import ChainConditionedTemporalEncoding
from bridgegraph.synth.gen_benign import generate, validate_distribution


def _timestamp(day: str) -> float:
    return pd.Timestamp(day, tz="UTC").timestamp()


def _anomaly_frame() -> pd.DataFrame:
    categories = ["exploit", "phishing", "mixer", "bridge_compromise"]
    modes = ["lm", "bm", "ps", "rq", "if", "lc"]
    bridges = ["wormhole", "layerzero", "stargate", "multichain", "across", "zkbridge"]
    rows = []
    dates = ["2024-01-10", "2024-09-10", "2025-03-10"]
    for split_idx, split in enumerate(["train", "val", "test"]):
        for incident in range(12):
            category = categories[incident % len(categories)]
            base = _timestamp(dates[split_idx]) + incident * 3600.0
            for hop in range(3):
                rows.append(
                    {
                        "node_id": f"anom_{split}_{incident}_{hop}",
                        "category": category,
                        "timestamp": base + hop * 90.0,
                        "chain_id": (incident + hop) % 6,
                        "split": split,
                        "incident_id": f"incident_{split}_{incident}",
                        "num_hops": 3,
                        "hop_position": hop,
                        "total_value": 50000.0 + incident * 1000.0 + hop * 250.0,
                        "degree": 2 if hop == 1 else 1,
                        "in_degree": 1 if hop > 0 else 0,
                        "out_degree": 1 if hop < 2 else 0,
                        "mode": modes[(incident + hop) % len(modes)],
                        "bridge": bridges[(incident + hop) % len(bridges)],
                        "two_source_confirmed": True,
                    }
                )
    return pd.DataFrame(rows)


def _negative_frame(count: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    split_dates = {"train": "2024-02-01", "val": "2024-10-01", "test": "2025-05-01"}
    for split, date in split_dates.items():
        for idx in range(count):
            rows.append(
                {
                    "node_id": f"neg_{split}_{idx}",
                    "timestamp": _timestamp(date) + idx * 60.0,
                    "chain_id": int(rng.integers(0, 6)),
                    "split": split,
                    "num_hops": int(rng.integers(1, 4)),
                    "hop_position": 0,
                    "total_value": float(rng.lognormal(mean=8.0, sigma=0.8)),
                    "degree": int(rng.integers(0, 4)),
                    "in_degree": int(rng.integers(0, 3)),
                    "out_degree": int(rng.integers(0, 3)),
                }
            )
    return pd.DataFrame(rows)


def _reference() -> dict:
    return {
        "value_samples": [1000, 1500, 2000, 2800, 3600, 5000],
        "num_hops_samples": [1, 2, 2, 3, 3, 4],
        "settlement_seconds_samples": [30, 45, 60, 120, 180, 240],
        "mode_probs": {"lm": 2, "bm": 2, "ps": 3, "rq": 1, "if": 1, "lc": 1},
        "bridge_probs": {"wormhole": 2, "layerzero": 2, "stargate": 2, "hop": 1, "across": 1, "zkbridge": 1},
    }


def _write_inputs(out_dir: Path) -> dict:
    anomaly = _anomaly_frame()
    paths = {}
    for split in ["train", "val", "test"]:
        path = out_dir / f"{split}.parquet"
        anomaly[anomaly["split"].eq(split)].to_parquet(path, index=False)
        paths[split] = str(path)
    reference = _reference()
    benign = generate(reference, num_trajectories=90, seed=7)
    validate_distribution(reference, benign, threshold=1e9)
    benign_path = out_dir / "benign.parquet"
    negative_path = out_dir / "negpool.parquet"
    benign.to_parquet(benign_path, index=False)
    _negative_frame(120, seed=11).to_parquet(negative_path, index=False)
    paths["benign"] = str(benign_path)
    paths["negpool"] = str(negative_path)
    return paths


def _check_ccte() -> dict:
    encoder = ChainConditionedTemporalEncoding(d_t=8)
    t = torch.tensor([1_700_000_000.0, 1_700_000_060.0], dtype=torch.float64)
    eth = encoder(t, torch.tensor([0, 0]))
    sol = encoder(t, torch.tensor([5, 5]))
    if torch.allclose(eth[:, 1:], sol[:, 1:]):
        raise ValueError("CCTE harmonics are not chain-sensitive")
    if not torch.allclose(eth[:, 0], sol[:, 0]):
        raise ValueError("CCTE base phase must be chain-independent")
    return {"base_phase_delta": float((eth[1, 0] - eth[0, 0]).detach()), "chain_sensitive": True}


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="bridgegraph_contract_") as tmp:
        paths = _write_inputs(Path(tmp))
        dataset = BridgeGraphDataset(
            anomaly_path=paths["train"],
            val_path=paths["val"],
            test_path=paths["test"],
            benign_path=paths["benign"],
            negpool_path=paths["negpool"],
            max_nodes=300,
            seed=42,
        )
        results = {}
        for method in ["bridgegraph", "hgt_no_bridge", "heuristic"]:
            result = run_method(dataset, method, seed=42, epochs=8, hidden_dim=64, pretrain_epochs=1)
            results[method] = {
                "train": result.train_metrics,
                "val": result.val_metrics,
                "test": result.metrics,
            }
        payload = {
            "num_nodes": dataset.num_nodes,
            "num_edges": int(dataset.edge_type.numel()),
            "ccte": _check_ccte(),
            "results": results,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
