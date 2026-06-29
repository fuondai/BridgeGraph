import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression


EDGE_TYPE_MAP = {"tx": 0, "lm": 1, "bm": 2, "ps": 3, "rq": 4, "if": 5, "lc": 6}


class BridgeEventMatcher:
    def __init__(self, settlement_tolerance: float = 300.0):
        self.settlement_tolerance = settlement_tolerance

    def match(self, source_events, dest_events):
        raw_scores = []
        for se in source_events:
            best_score = 0.0
            for de in dest_events:
                score = self._agreement_score(se, de)
                best_score = max(best_score, score)
            raw_scores.append(best_score)
        return raw_scores

    def _agreement_score(self, src, dst):
        src_val = float(src.get("value", 0.0))
        dst_val = float(dst.get("value", 0.0))
        if src_val <= 0:
            return 0.0
        value_ratio = min(dst_val, src_val) / max(dst_val, src_val)
        src_ts = float(src.get("timestamp", 0.0))
        dst_ts = float(dst.get("timestamp", 0.0))
        time_diff = abs(dst_ts - src_ts)
        if time_diff > self.settlement_tolerance:
            return 0.0
        time_score = 1.0 - (time_diff / self.settlement_tolerance)
        src_intent = str(src.get("intent_id", ""))
        dst_intent = str(dst.get("intent_id", ""))
        if src_intent and dst_intent and src_intent == dst_intent:
            intent_score = 1.0
        else:
            intent_score = 0.0
        src_nonce = int(src.get("nonce", -1))
        dst_nonce = int(dst.get("nonce", -1))
        if src_nonce >= 0 and dst_nonce >= 0 and src_nonce == dst_nonce:
            nonce_score = 0.5
        else:
            nonce_score = 0.0
        return (0.6 * value_ratio) + (0.25 * time_score) + (0.10 * intent_score) + (0.05 * nonce_score)

    def compute_raw_scores(self, frame):
        if "degree" not in frame.columns:
            return {}
        node_cold_start = frame["degree"].fillna(0) <= 2
        if not node_cold_start.any():
            return {}
        raw_scores = {}
        for node_id in frame.loc[node_cold_start, "node_id"].unique():
            node_events = frame[frame["node_id"] == node_id]
            source_events = node_events[node_events["mode_id"].isin([EDGE_TYPE_MAP["lm"], EDGE_TYPE_MAP["bm"]])].to_dict("records")
            dest_events = node_events[node_events["mode_id"].isin([EDGE_TYPE_MAP["lm"], EDGE_TYPE_MAP["bm"], EDGE_TYPE_MAP["ps"], EDGE_TYPE_MAP["lc"]])].to_dict("records")
            if source_events and dest_events:
                raw_scores[str(node_id)] = self.match(source_events, dest_events)
        return raw_scores


class IsotonicCalibrator:
    def __init__(self):
        self.ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, raw_scores, labels):
        if len(raw_scores) < 2:
            return self
        self.ir.fit(raw_scores, labels)
        return self

    def calibrate(self, raw_scores):
        if not raw_scores:
            return raw_scores
        return self.ir.transform(raw_scores).tolist()


class ColdStartHandler:
    def __init__(self, settlement_tolerance: float = 300.0):
        self.matcher = BridgeEventMatcher(settlement_tolerance=settlement_tolerance)
        self.calibrator = IsotonicCalibrator()
        self._fitted = False

    def fit_calibrator(self, frame, labels_dict):
        raw = self.matcher.compute_raw_scores(frame)
        if not raw:
            self._fitted = True
            return
        raw_scores = []
        binary_labels = []
        for node_id, scores in raw.items():
            label = labels_dict.get(node_id, 0)
            binary_labels.append(label)
            raw_scores.append(max(scores) if scores else 0.0)
        if len(raw_scores) >= 2:
            self.calibrator.fit(raw_scores, binary_labels)
        self._fitted = True

    def predict_proba(self, node_ids, raw_scores_dict):
        if not self._fitted:
            return {}
        calibrated = {}
        for nid in node_ids:
            key = str(nid)
            scores = raw_scores_dict.get(key, [])
            if not scores:
                calibrated[key] = 0.0
            else:
                max_raw = max(scores)
                cal_scores = self.calibrator.calibrate([max_raw])
                calibrated[key] = cal_scores[0] if cal_scores else 0.0
        return calibrated
