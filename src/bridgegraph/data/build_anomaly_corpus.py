import argparse
from pathlib import Path

import pandas as pd

from bridgegraph.provenance.validation import load_events, source_host, validate_events


def _node_record(event: dict, node: dict, position: int) -> dict:
    sources = {source_host(source) for source in event["sources"]}
    sources.discard("")
    source_value = float(node.get("source_value", node.get("total_value", 0.0)) or 0.0)
    destination_value = float(node.get("destination_value", node.get("total_value", source_value)) or 0.0)
    if source_value > 0 and destination_value > 0:
        conservation_error = abs(1.0 - destination_value / source_value)
    else:
        conservation_error = 0.0
    return {
        "node_id": str(node["node_id"]),
        "category": str(event["category"]),
        "timestamp": node.get("timestamp", event["timestamp"]),
        "chain_name": str(node.get("chain_name", node.get("chain", event.get("chain_name", "eth")))).lower(),
        "split": str(node.get("split", event.get("split", "unknown"))),
        "incident_id": str(event["incident_id"]),
        "num_hops": int(node.get("num_hops", len(event["nodes"]))),
        "hop_position": int(node.get("hop_position", position)),
        "total_value": float(node.get("total_value", max(source_value, destination_value))),
        "degree": int(node.get("degree", max(1, len(event["nodes"]) - 1))),
        "in_degree": int(node.get("in_degree", 1 if position > 0 else 0)),
        "out_degree": int(node.get("out_degree", 1 if position < len(event["nodes"]) - 1 else 0)),
        "mode": str(node.get("mode", event.get("mode", "tx"))).lower(),
        "bridge": str(node.get("bridge", event.get("bridge", "wormhole"))).lower(),
        "two_source_confirmed": bool(len(sources) >= 2 and conservation_error <= 0.03),
        "conservation_error": conservation_error,
    }


def build_corpus(path: str, two_source_required: bool) -> pd.DataFrame:
    events = load_events(path)
    report = validate_events(events, two_source_required=two_source_required)
    if not report["valid"]:
        raise ValueError("; ".join(report["errors"]))
    rows = []
    for event in events:
        for position, node in enumerate(event["nodes"]):
            rows.append(_node_record(event, node, position))
    if not rows:
        raise ValueError("provenance input produced no anomaly rows")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--postmortem-sources", required=True)
    parser.add_argument("--two-source-required", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    frame = build_corpus(args.postmortem_sources, args.two_source_required)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)


if __name__ == "__main__":
    main()
