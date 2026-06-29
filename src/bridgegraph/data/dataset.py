from pathlib import Path

import numpy as np
import pandas as pd
import torch


EDGE_TYPE_MAP = {"tx": 0, "lm": 1, "bm": 2, "ps": 3, "rq": 4, "if": 5, "lc": 6}
BRIDGES = [
    "wormhole",
    "layerzero",
    "multichain",
    "stargate",
    "across",
    "uniswapx",
    "hop",
    "cbridge",
    "synapse",
    "hyperlane",
    "zkbridge",
]
BRIDGE_MAP = {name: i for i, name in enumerate(BRIDGES)}
CHAIN_IDS = ["eth", "bsc", "polygon", "arbitrum", "avalanche", "solana"]
CHAIN_MAP = {name: i for i, name in enumerate(CHAIN_IDS)}
NUM_BRIDGES = len(BRIDGES)


def _read_parquet(path: str) -> pd.DataFrame:
    parquet_path = Path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(str(parquet_path))
    return pd.read_parquet(parquet_path)


def _timestamp_seconds(series: pd.Series, name: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"{name} contains missing timestamps")
    if pd.api.types.is_numeric_dtype(series):
        return series.astype("float64")
    return pd.to_datetime(series, utc=True).astype("int64").astype("float64") / 1_000_000_000.0


def _chain_ids(df: pd.DataFrame) -> pd.Series:
    if "chain_id" in df.columns:
        return pd.to_numeric(df["chain_id"], errors="coerce").fillna(0).astype(int).clip(0, len(CHAIN_IDS) - 1)
    if "chain_name" in df.columns:
        return df["chain_name"].astype(str).str.lower().map(CHAIN_MAP).fillna(0).astype(int)
    return pd.Series(np.zeros(len(df), dtype=int), index=df.index)


def _mode_id(value) -> int:
    return EDGE_TYPE_MAP.get(str(value).lower(), 0)


def _bridge_id(value) -> int:
    return BRIDGE_MAP.get(str(value).lower(), 0)


def _numeric_column(df: pd.DataFrame, name: str, default: float, lower: float | None = None) -> pd.Series:
    if name in df.columns:
        values = pd.to_numeric(df[name], errors="coerce").fillna(default)
    else:
        values = pd.Series(np.full(len(df), default), index=df.index)
    if lower is not None:
        values = values.clip(lower=lower)
    return values


def _normalise_max_nodes(value: int | None) -> int | None:
    if value is None:
        return None
    value = int(value)
    return None if value <= 0 else value


class BridgeGraphDataset:
    def __init__(
        self,
        anomaly_path: str,
        benign_path: str,
        negpool_path: str,
        val_path: str | None = None,
        test_path: str | None = None,
        max_nodes: int | None = 500,
        seed: int = 42,
        train_end: str = "2024-06-30",
        val_end: str = "2024-12-31",
    ):
        self.rng = np.random.default_rng(seed)
        self.train_end = pd.Timestamp(train_end, tz="UTC").timestamp()
        self.val_end = pd.Timestamp(val_end, tz="UTC").timestamp()

        anomaly_df = self._load_anomaly_splits(anomaly_path, val_path, test_path)
        benign_df, benign_edges = self._normalise_benign(_read_parquet(benign_path))
        neg_df = self._normalise_negative(_read_parquet(negpool_path))
        frame = pd.concat([anomaly_df, benign_df, neg_df], ignore_index=True)
        frame = self._deduplicate_nodes(frame)
        frame = self._assign_splits(frame)
        frame = self._sample_nodes(frame, _normalise_max_nodes(max_nodes))
        frame = frame.sort_values(["split_order", "timestamp", "node_id"]).reset_index(drop=True)

        self.frame = frame
        self.num_nodes = len(frame)
        self.labels = torch.tensor(frame["is_anomalous"].astype(int).to_numpy(), dtype=torch.long)
        self.categories = frame["category"].astype(str).tolist()
        self.chain_ids = torch.tensor(frame["chain_id"].astype(int).to_numpy(), dtype=torch.long)
        self.timestamps = torch.tensor(frame["timestamp"].astype("float64").to_numpy(), dtype=torch.float32)
        self.train_mask, self.val_mask, self.test_mask = self._build_masks(frame)
        self.node_features = self._build_features(frame)
        self.edge_index, self.edge_type, self.edge_bridge = self._build_graph(frame, benign_edges)
        self._check_split_integrity(frame)

    @property
    def num_features(self) -> int:
        return int(self.node_features.shape[1])

    def _load_anomaly_splits(self, train_path: str, val_path: str | None, test_path: str | None) -> pd.DataFrame:
        frames = []
        for path, split in [(train_path, "train"), (val_path, "val"), (test_path, "test")]:
            if path is None:
                continue
            df = _read_parquet(path)
            if "split" not in df.columns:
                df = df.copy()
                df["split"] = split
            frames.append(df)
        if not frames:
            raise ValueError("at least one anomaly parquet is required")
        return self._normalise_anomaly(pd.concat(frames, ignore_index=True))

    def _normalise_anomaly(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in ["node_id", "category", "timestamp"] if column not in df.columns]
        if missing:
            raise ValueError(f"anomaly data is missing required columns: {', '.join(missing)}")
        out = pd.DataFrame(index=df.index)
        out["node_id"] = df["node_id"].astype(str)
        out["category"] = df["category"].astype(str)
        out["timestamp"] = _timestamp_seconds(df["timestamp"], "anomaly.timestamp")
        out["chain_id"] = _chain_ids(df)
        out["is_anomalous"] = True
        out["split"] = df["split"].astype(str) if "split" in df.columns else "unknown"
        out["incident_id"] = df["incident_id"].astype(str) if "incident_id" in df.columns else out["node_id"]
        out["num_hops"] = _numeric_column(df, "num_hops", 1, lower=1)
        out["hop_position"] = _numeric_column(df, "hop_position", 0)
        out["total_value"] = _numeric_column(df, "total_value", 0.0, lower=0.0)
        out["degree"] = _numeric_column(df, "degree", 1, lower=0)
        out["in_degree"] = _numeric_column(df, "in_degree", 1, lower=0)
        out["out_degree"] = _numeric_column(df, "out_degree", 1, lower=0)
        out["mode_id"] = df["mode"].map(_mode_id) if "mode" in df.columns else 0
        out["bridge_id"] = df["bridge"].map(_bridge_id) if "bridge" in df.columns else 0
        out["two_source_confirmed"] = df["two_source_confirmed"].astype(bool) if "two_source_confirmed" in df.columns else True
        return out

    def _normalise_benign(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        if "hops" not in df.columns:
            return self._normalise_flat_benign(df), pd.DataFrame()

        records = []
        edges = []
        for row_idx, row in df.iterrows():
            trajectory_id = str(row.get("traj_id", f"trajectory_{row_idx}"))
            num_hops = int(row.get("num_hops", 1))
            base_timestamp = float(row.get("start_timestamp", 0.0))
            if base_timestamp <= 0 and row.get("timestamp", None) is not None:
                base_timestamp = float(pd.to_datetime(row["timestamp"], utc=True).timestamp())
            if base_timestamp <= 0:
                raise ValueError("benign trajectories require start_timestamp or timestamp")

            for hop in list(row["hops"]):
                hop_timestamp = float(hop.get("timestamp", 0.0))
                timestamp = hop_timestamp if hop_timestamp > 1_000_000_000 else base_timestamp + hop_timestamp
                bridge = str(hop.get("bridge", "wormhole")).lower()
                mode = str(hop.get("mode", "tx")).lower()
                src = str(hop.get("src_addr", "")).strip()
                dst = str(hop.get("dst_addr", "")).strip()
                if not src or not dst:
                    raise ValueError(f"benign trajectory {trajectory_id} has a hop without endpoints")
                value = float(hop.get("value", row.get("total_value", 0.0)))
                src_chain = int(hop.get("src_chain_id", hop.get("chain_id", row.get("chain_id", 0))))
                dst_chain = int(hop.get("dst_chain_id", hop.get("chain_id", src_chain)))

                for node_id, chain_id, degree_side in [(src, src_chain, "out"), (dst, dst_chain, "in")]:
                    records.append(
                        {
                            "node_id": node_id,
                            "category": "benign",
                            "timestamp": timestamp,
                            "chain_id": max(0, min(chain_id, len(CHAIN_IDS) - 1)),
                            "is_anomalous": False,
                            "split": "unknown",
                            "incident_id": trajectory_id,
                            "num_hops": num_hops,
                            "hop_position": int(hop.get("hop_id", 0)),
                            "total_value": value,
                            "degree": max(1, num_hops),
                            "in_degree": 1 if degree_side == "in" else 0,
                            "out_degree": 1 if degree_side == "out" else 0,
                            "mode_id": _mode_id(mode),
                            "bridge_id": _bridge_id(bridge),
                            "two_source_confirmed": True,
                        }
                    )
                edges.append({"src": src, "dst": dst, "mode_id": _mode_id(mode), "bridge_id": _bridge_id(bridge)})

        if not records:
            raise ValueError("benign trajectory input produced no nodes")
        return pd.DataFrame(records), pd.DataFrame(edges)

    def _normalise_flat_benign(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in ["node_id", "timestamp"] if column not in df.columns]
        if missing:
            raise ValueError(f"benign data is missing required columns: {', '.join(missing)}")
        out = pd.DataFrame(index=df.index)
        out["node_id"] = df["node_id"].astype(str)
        out["category"] = "benign"
        out["timestamp"] = _timestamp_seconds(df["timestamp"], "benign.timestamp")
        out["chain_id"] = _chain_ids(df)
        out["is_anomalous"] = False
        out["split"] = df["split"].astype(str) if "split" in df.columns else "unknown"
        out["incident_id"] = df["trajectory_id"].astype(str) if "trajectory_id" in df.columns else out["node_id"]
        out["num_hops"] = _numeric_column(df, "num_hops", 1, lower=1)
        out["hop_position"] = _numeric_column(df, "hop_position", 0)
        out["total_value"] = _numeric_column(df, "total_value", 0.0, lower=0.0)
        out["degree"] = _numeric_column(df, "degree", 1, lower=0)
        out["in_degree"] = _numeric_column(df, "in_degree", 1, lower=0)
        out["out_degree"] = _numeric_column(df, "out_degree", 1, lower=0)
        out["mode_id"] = df["mode"].map(_mode_id) if "mode" in df.columns else 0
        out["bridge_id"] = df["bridge"].map(_bridge_id) if "bridge" in df.columns else 0
        out["two_source_confirmed"] = True
        return out

    def _normalise_negative(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in ["node_id", "timestamp"] if column not in df.columns]
        if missing:
            raise ValueError(f"negative pool is missing required columns: {', '.join(missing)}")
        out = pd.DataFrame(index=df.index)
        out["node_id"] = df["node_id"].astype(str)
        out["category"] = "benign_background"
        out["timestamp"] = _timestamp_seconds(df["timestamp"], "negative.timestamp")
        out["chain_id"] = _chain_ids(df)
        out["is_anomalous"] = False
        out["split"] = df["split"].astype(str) if "split" in df.columns else "unknown"
        out["incident_id"] = out["node_id"]
        out["num_hops"] = _numeric_column(df, "num_hops", 1, lower=1)
        out["hop_position"] = _numeric_column(df, "hop_position", 0)
        out["total_value"] = _numeric_column(df, "total_value", 0.0, lower=0.0)
        out["degree"] = _numeric_column(df, "degree", 0, lower=0)
        out["in_degree"] = _numeric_column(df, "in_degree", 0, lower=0)
        out["out_degree"] = _numeric_column(df, "out_degree", 0, lower=0)
        out["mode_id"] = 0
        out["bridge_id"] = 0
        out["two_source_confirmed"] = True
        return out

    def _deduplicate_nodes(self, frame: pd.DataFrame) -> pd.DataFrame:
        conflicts = frame.groupby("node_id")["is_anomalous"].nunique()
        bad = conflicts[conflicts > 1]
        if not bad.empty:
            raise ValueError(f"label conflicts for node ids: {', '.join(bad.index[:5])}")
        return frame.sort_values("timestamp").drop_duplicates("node_id", keep="last")

    def _assign_splits(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        unknown = out["split"].eq("unknown") | out["split"].isna()
        out.loc[unknown & (out["timestamp"] <= self.train_end), "split"] = "train"
        out.loc[unknown & (out["timestamp"] > self.train_end) & (out["timestamp"] <= self.val_end), "split"] = "val"
        out.loc[unknown & (out["timestamp"] > self.val_end), "split"] = "test"
        invalid = sorted(set(out["split"]) - {"train", "val", "test"})
        if invalid:
            raise ValueError(f"invalid split values: {invalid}")
        out["split_order"] = out["split"].map({"train": 0, "val": 1, "test": 2}).astype(int)
        return out

    def _sample_nodes(self, frame: pd.DataFrame, max_nodes: int | None) -> pd.DataFrame:
        if max_nodes is None or len(frame) <= max_nodes:
            return frame
        if max_nodes < 3:
            raise ValueError("max_nodes must leave room for train, validation, and test splits")

        positives = frame[frame["is_anomalous"]]
        negatives = frame[~frame["is_anomalous"]]
        pos_target = min(len(positives), max(1, max_nodes // 2))
        neg_target = min(len(negatives), max_nodes - pos_target)
        if neg_target == 0 and len(negatives) > 0:
            neg_target = 1
            pos_target = max_nodes - 1

        selected = []
        for source, target in [(positives, pos_target), (negatives, neg_target)]:
            if target <= 0 or source.empty:
                continue
            remaining = target
            group_rows = []
            groups = list(source.groupby("split", sort=False))
            for split_idx, (_, group) in enumerate(groups):
                if split_idx == len(groups) - 1:
                    count = min(len(group), remaining)
                else:
                    count = min(len(group), max(1, int(round(target * len(group) / len(source)))))
                if count > 0:
                    group_rows.append(group.sample(n=count, random_state=int(self.rng.integers(0, 2**31 - 1))))
                    remaining -= count
            if group_rows:
                selected.append(pd.concat(group_rows))

        if not selected:
            raise ValueError("node sampling received an empty frame")
        sampled = pd.concat(selected)
        if len(sampled) < max_nodes:
            rest = frame.drop(sampled.index, errors="ignore")
            fill_n = min(max_nodes - len(sampled), len(rest))
            if fill_n > 0:
                sampled = pd.concat(
                    [sampled, rest.sample(n=fill_n, random_state=int(self.rng.integers(0, 2**31 - 1)))]
                )
        return sampled.head(max_nodes)

    def _build_masks(self, frame: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        train_mask = torch.tensor(frame["split"].eq("train").to_numpy(), dtype=torch.bool)
        val_mask = torch.tensor(frame["split"].eq("val").to_numpy(), dtype=torch.bool)
        test_mask = torch.tensor(frame["split"].eq("test").to_numpy(), dtype=torch.bool)
        if not train_mask.any() or not val_mask.any() or not test_mask.any():
            counts = frame["split"].value_counts().to_dict()
            raise ValueError(f"train/val/test splits must all be non-empty, got {counts}")
        return train_mask, val_mask, test_mask

    def _build_features(self, frame: pd.DataFrame) -> torch.Tensor:
        raw = np.column_stack(
            [
                frame["chain_id"].to_numpy(dtype=np.float32),
                np.log1p(frame["total_value"].to_numpy(dtype=np.float32)),
                np.sqrt(frame["total_value"].to_numpy(dtype=np.float32)),
                frame["degree"].to_numpy(dtype=np.float32),
                frame["in_degree"].to_numpy(dtype=np.float32),
                frame["out_degree"].to_numpy(dtype=np.float32),
                frame["num_hops"].to_numpy(dtype=np.float32),
                frame["hop_position"].to_numpy(dtype=np.float32),
                frame["mode_id"].to_numpy(dtype=np.float32),
                frame["bridge_id"].to_numpy(dtype=np.float32),
                (frame["degree"].to_numpy(dtype=np.float32) <= 2).astype(np.float32),
            ]
        )
        train = raw[self.train_mask.numpy()]
        mean = train.mean(axis=0, keepdims=True)
        std = train.std(axis=0, keepdims=True)
        return torch.tensor((raw - mean) / np.maximum(std, 1e-6), dtype=torch.float32)

    def _build_graph(self, frame: pd.DataFrame, benign_edges: pd.DataFrame):
        node_index = {node_id: idx for idx, node_id in enumerate(frame["node_id"].astype(str))}
        src, dst, edge_type, edge_bridge = [], [], [], []

        if not benign_edges.empty:
            for edge in benign_edges.itertuples(index=False):
                if edge.src in node_index and edge.dst in node_index:
                    src.append(node_index[edge.src])
                    dst.append(node_index[edge.dst])
                    edge_type.append(int(edge.mode_id))
                    edge_bridge.append(int(edge.bridge_id))

        for _, group in frame[frame["is_anomalous"]].groupby("incident_id"):
            ordered = group.sort_values(["timestamp", "hop_position"])
            node_ids = ordered["node_id"].tolist()
            modes = ordered["mode_id"].tolist()
            bridges = ordered["bridge_id"].tolist()
            for idx in range(len(node_ids) - 1):
                source = node_index.get(node_ids[idx])
                target = node_index.get(node_ids[idx + 1])
                if source is not None and target is not None:
                    src.append(source)
                    dst.append(target)
                    edge_type.append(int(modes[idx + 1]))
                    edge_bridge.append(int(bridges[idx + 1]))

        if not src:
            return (
                torch.empty((2, 0), dtype=torch.long),
                torch.empty((0,), dtype=torch.long),
                torch.empty((0,), dtype=torch.long),
            )
        return (
            torch.tensor([src, dst], dtype=torch.long),
            torch.tensor(edge_type, dtype=torch.long),
            torch.tensor(edge_bridge, dtype=torch.long),
        )

    def _check_split_integrity(self, frame: pd.DataFrame) -> None:
        train_bad = frame[frame["split"].eq("train") & (frame["timestamp"] > self.train_end)]
        val_bad = frame[
            frame["split"].eq("val")
            & ((frame["timestamp"] <= self.train_end) | (frame["timestamp"] > self.val_end))
        ]
        test_bad = frame[frame["split"].eq("test") & (frame["timestamp"] <= self.val_end)]
        if len(train_bad) or len(val_bad) or len(test_bad):
            raise ValueError(
                "temporal leakage detected: "
                f"train={len(train_bad)}, val={len(val_bad)}, test={len(test_bad)}"
            )
