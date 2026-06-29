from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon

from bridgegraph.models.core import CrossChainContrastiveLoss
from bridgegraph.models.model import BridgeGraphModel


SUPPORTED_METHODS = {"bridgegraph", "hgt_no_bridge", "heuristic"}


@dataclass
class TrainResult:
    method: str
    metrics: dict
    val_metrics: dict
    train_metrics: dict
    model: nn.Module | None = None


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def classification_metrics(preds, labels) -> dict:
    preds = np.asarray(preds, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    neg_precision = tn / (tn + fn) if (tn + fn) else 0.0
    neg_recall = tn / (tn + fp) if (tn + fp) else 0.0
    neg_f1 = 2 * neg_precision * neg_recall / (neg_precision + neg_recall) if (neg_precision + neg_recall) else 0.0
    return {
        "macro_f1": float((f1 + neg_f1) / 2.0),
        "f1_binary": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "accuracy": float((tp + tn) / len(labels)) if len(labels) else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def bootstrap_ci(values, n_resamples: int = 10000, confidence: float = 0.95, seed: int = 42) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        raise ValueError("bootstrap_ci requires at least one value")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    resamples = rng.choice(values, size=(n_resamples, len(values)), replace=True)
    stats = np.mean(resamples, axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower = np.percentile(stats, 100.0 * alpha)
    upper = np.percentile(stats, 100.0 * (1.0 - alpha))
    return float(lower), float(upper)


def paired_wilcoxon(a, b) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return None


def _model_logits(model: nn.Module, dataset, **kwargs) -> torch.Tensor:
    return model(
        dataset.node_features,
        dataset.edge_index,
        dataset.edge_type,
        dataset.edge_bridge,
        dataset.timestamps,
        dataset.chain_ids,
        **kwargs,
    )


def _encoder_embeddings(model: nn.Module, dataset) -> torch.Tensor:
    if not hasattr(model, "encode"):
        raise TypeError("model must expose an encode method")
    return model.encode(
        dataset.node_features,
        dataset.edge_index,
        dataset.edge_type,
        dataset.edge_bridge,
        dataset.timestamps,
        dataset.chain_ids,
    )


def _sample_xccl_pairs(
    dataset,
    max_pairs: int = 1024,
    negative_budget: int = 4096,
    two_source_only: bool = True,
):
    if dataset.edge_type.numel() == 0:
        return None, None, None

    src, dst = dataset.edge_index
    cross_chain = dataset.edge_type > 0
    pair_mask = cross_chain

    if two_source_only and "two_source_confirmed" in dataset.frame.columns:
        ts_confirmed = torch.tensor(
            dataset.frame["two_source_confirmed"].astype(bool).to_numpy(),
            dtype=torch.bool,
            device=src.device,
        )
        upper = len(ts_confirmed) - 1
        src_in_ts = ts_confirmed[src.clamp(0, upper)]
        dst_in_ts = ts_confirmed[dst.clamp(0, upper)]
        pair_mask = pair_mask & src_in_ts & dst_in_ts

    if not pair_mask.any():
        pair_mask = cross_chain

    pair_idx = pair_mask.nonzero(as_tuple=True)[0]
    if pair_idx.numel() == 0:
        return None, None, None

    chosen_count = min(max_pairs, pair_idx.numel())
    perm = torch.randperm(pair_idx.numel(), device=pair_idx.device)[:chosen_count]
    chosen_edges = pair_idx[perm]
    h_u = src[chosen_edges]
    h_v = dst[chosen_edges]

    neg_candidates = torch.where(dataset.labels == 0)[0]
    if len(neg_candidates) < 2:
        neg_candidates = torch.arange(dataset.node_features.size(0), device=dataset.edge_index.device)
    neg_count = min(negative_budget, len(neg_candidates))
    neg_perm = torch.randperm(len(neg_candidates), device=neg_candidates.device)[:neg_count]
    negatives = neg_candidates[neg_perm]

    return h_u, h_v, negatives


def pretrain_xccl(
    model: nn.Module,
    dataset,
    epochs: int = 50,
    lr: float = 0.001,
    weight_decay: float = 0.01,
    max_pairs: int = 1024,
    negative_budget: int = 4096,
    temperature: float = 0.07,
    two_source_only: bool = True,
) -> None:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = CrossChainContrastiveLoss(temperature=temperature)
    for _ in range(epochs):
        optimizer.zero_grad()
        h_u, h_v, negatives = _sample_xccl_pairs(
            dataset,
            max_pairs=max_pairs,
            negative_budget=negative_budget,
            two_source_only=two_source_only,
        )
        if h_u is None:
            continue
        embeddings = _encoder_embeddings(model, dataset)
        loss = criterion(embeddings[h_u], embeddings[h_v], embeddings[negatives])
        loss.backward()
        optimizer.step()


def evaluate_model(model: nn.Module, dataset, mask: torch.Tensor, **kwargs) -> dict:
    model.eval()
    with torch.no_grad():
        logits = _model_logits(model, dataset, **kwargs)
        preds = logits[mask].argmax(dim=1).cpu().numpy()
        labels = dataset.labels[mask].cpu().numpy()
    return classification_metrics(preds, labels)


def _class_weights(labels: torch.Tensor) -> torch.Tensor:
    counts = torch.bincount(labels, minlength=2).float()
    weights = counts.sum() / counts.clamp_min(1.0)
    return weights / weights.mean()


def build_model(method: str, in_dim: int, hidden_dim: int, num_bridges: int = 11) -> nn.Module:
    if method == "bridgegraph":
        return BridgeGraphModel(in_dim=in_dim, hidden_dim=hidden_dim, num_classes=2, num_bridges=num_bridges)
    if method == "hgt_no_bridge":
        return BridgeGraphModel(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_classes=2,
            num_bridges=num_bridges,
            ablation="no-btmp",
        )
    raise ValueError(f"unsupported trainable method: {method}")


def train_ablation(
    dataset,
    ablation: str,
    seed: int,
    epochs: int,
    hidden_dim: int = 256,
    lr: float = 0.01,
    weight_decay: float = 0.01,
    xccl_weight: float = 0.05,
    pretrain_epochs: int = 0,
    negative_budget: int = 4096,
    two_source_only: bool = True,
    coldstart_scores=None,
    coldstart_mask=None,
) -> TrainResult:
    set_seed(seed)
    model = BridgeGraphModel(
        in_dim=dataset.num_features,
        hidden_dim=hidden_dim,
        num_classes=2,
        ablation=ablation,
    )
    model._node_ids = dataset.frame["node_id"].tolist() if hasattr(dataset, "frame") else None

    if ablation == "alpha0" and model.ccte is not None:
        model.ccte.alpha.data.fill_(0.0)
        model.ccte.alpha.requires_grad_(False)
    if ablation == "alpha1" and model.ccte is not None:
        model.ccte.alpha.data.fill_(1.0)
        model.ccte.alpha.requires_grad_(False)

    use_xccl = ablation not in {"no-xccl"}
    if use_xccl and pretrain_epochs > 0:
        pretrain_xccl(
            model,
            dataset,
            epochs=pretrain_epochs,
            max_pairs=1024,
            negative_budget=negative_budget,
            two_source_only=two_source_only,
        )

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=weight_decay)
    train_labels = dataset.labels[dataset.train_mask].clone()
    criterion = nn.CrossEntropyLoss(weight=_class_weights(train_labels))
    best_state = None
    best_val = -1.0

    coldstart_kwargs = {}
    if coldstart_mask is not None and coldstart_scores is not None:
        coldstart_kwargs["coldstart_mask"] = coldstart_mask
        coldstart_kwargs["coldstart_scores"] = coldstart_scores

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = _model_logits(model, dataset, **coldstart_kwargs)
        loss = criterion(logits[dataset.train_mask], train_labels)

        if use_xccl:
            embeddings = _encoder_embeddings(model, dataset)
            h_u, h_v, negatives = _sample_xccl_pairs(
                dataset,
                max_pairs=128,
                negative_budget=min(256, negative_budget),
                two_source_only=two_source_only,
            )
            if h_u is not None:
                embeddings_norm = F.normalize(embeddings, p=2, dim=-1)
                xccl_criterion = CrossChainContrastiveLoss(temperature=0.07)
                xccl_loss = xccl_criterion(embeddings_norm[h_u], embeddings_norm[h_v], embeddings_norm[negatives])
                loss = loss + xccl_weight * xccl_loss

        loss.backward()
        optimizer.step()

        val_metrics = evaluate_model(model, dataset, dataset.val_mask, **coldstart_kwargs)
        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(
        method=ablation,
        metrics=evaluate_model(model, dataset, dataset.test_mask, **coldstart_kwargs),
        val_metrics=evaluate_model(model, dataset, dataset.val_mask, **coldstart_kwargs),
        train_metrics=evaluate_model(model, dataset, dataset.train_mask, **coldstart_kwargs),
        model=model,
    )


def train_torch_method(
    dataset,
    method: str,
    seed: int,
    epochs: int,
    hidden_dim: int = 256,
    lr: float = 0.01,
    weight_decay: float = 0.01,
    train_labels_override: torch.Tensor | None = None,
    alpha_override: float | None = None,
    learn_alpha: bool = True,
    xccl_weight: float = 0.05,
    pretrain_epochs: int = 0,
    negative_budget: int = 4096,
    two_source_only: bool = True,
    coldstart_scores=None,
    coldstart_mask=None,
) -> TrainResult:
    set_seed(seed)
    model = build_model(method, dataset.num_features, hidden_dim)
    model._node_ids = dataset.frame["node_id"].tolist() if hasattr(dataset, "frame") else None
    if hasattr(model, "ccte") and model.ccte is not None and alpha_override is not None:
        model.ccte.alpha.data.fill_(float(alpha_override))
        model.ccte.alpha.requires_grad_(learn_alpha)

    use_xccl = method == "bridgegraph"
    if use_xccl and pretrain_epochs > 0:
        pretrain_xccl(
            model,
            dataset,
            epochs=pretrain_epochs,
            max_pairs=1024,
            negative_budget=negative_budget,
            two_source_only=two_source_only,
        )

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=weight_decay)
    train_labels = dataset.labels[dataset.train_mask].clone()
    if train_labels_override is not None:
        train_labels = train_labels_override.clone().long()
    criterion = nn.CrossEntropyLoss(weight=_class_weights(train_labels))
    best_state = None
    best_val = -1.0

    coldstart_kwargs = {}
    if coldstart_mask is not None and coldstart_scores is not None:
        coldstart_kwargs["coldstart_mask"] = coldstart_mask
        coldstart_kwargs["coldstart_scores"] = coldstart_scores

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = _model_logits(model, dataset, **coldstart_kwargs)
        loss = criterion(logits[dataset.train_mask], train_labels)

        if use_xccl:
            embeddings = _encoder_embeddings(model, dataset)
            h_u, h_v, negatives = _sample_xccl_pairs(
                dataset,
                max_pairs=128,
                negative_budget=min(256, negative_budget),
                two_source_only=two_source_only,
            )
            if h_u is not None:
                embeddings_norm = F.normalize(embeddings, p=2, dim=-1)
                xccl_criterion = CrossChainContrastiveLoss(temperature=0.07)
                xccl_loss = xccl_criterion(embeddings_norm[h_u], embeddings_norm[h_v], embeddings_norm[negatives])
                loss = loss + xccl_weight * xccl_loss

        loss.backward()
        optimizer.step()

        val_metrics = evaluate_model(model, dataset, dataset.val_mask, **coldstart_kwargs)
        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(
        method=method,
        metrics=evaluate_model(model, dataset, dataset.test_mask, **coldstart_kwargs),
        val_metrics=evaluate_model(model, dataset, dataset.val_mask, **coldstart_kwargs),
        train_metrics=evaluate_model(model, dataset, dataset.train_mask, **coldstart_kwargs),
        model=model,
    )


def _heuristic_score(frame) -> np.ndarray:
    return (
        np.log1p(frame["total_value"].to_numpy(dtype=np.float64))
        + 0.20 * frame["num_hops"].to_numpy(dtype=np.float64)
        + 0.10 * frame["mode_id"].to_numpy(dtype=np.float64)
        + 0.05 * frame["bridge_id"].to_numpy(dtype=np.float64)
        + 0.25 * (frame["degree"].to_numpy(dtype=np.float64) <= 2).astype(np.float64)
    )


def run_heuristic(dataset) -> TrainResult:
    scores = _heuristic_score(dataset.frame)
    val_scores = scores[dataset.val_mask.numpy()]
    val_labels = dataset.labels[dataset.val_mask].numpy()
    thresholds = np.quantile(val_scores, np.linspace(0.05, 0.95, 37))
    best_threshold = thresholds[0]
    best_f1 = -1.0
    for threshold in thresholds:
        metrics = classification_metrics((val_scores >= threshold).astype(int), val_labels)
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_threshold = threshold

    def eval_mask(mask: torch.Tensor) -> dict:
        mask_np = mask.numpy()
        return classification_metrics((scores[mask_np] >= best_threshold).astype(int), dataset.labels[mask].numpy())

    return TrainResult(
        method="heuristic",
        metrics=eval_mask(dataset.test_mask),
        val_metrics=eval_mask(dataset.val_mask),
        train_metrics=eval_mask(dataset.train_mask),
        model=None,
    )


def run_method(dataset, method: str, seed: int, epochs: int, hidden_dim: int = 256, **kwargs) -> TrainResult:
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"unsupported method '{method}'. Supported methods: {', '.join(sorted(SUPPORTED_METHODS))}")
    if method == "heuristic":
        return run_heuristic(dataset)
    return train_torch_method(dataset, method, seed, epochs, hidden_dim=hidden_dim, **kwargs)


def model_embeddings(model: nn.Module, dataset) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        embeddings = _encoder_embeddings(model, dataset)
    return F.normalize(embeddings, p=2, dim=-1)
