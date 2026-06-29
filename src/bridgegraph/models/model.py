import torch
import torch.nn as nn
import torch.nn.functional as F

from bridgegraph.models.core import BridgeTypedMessagePassing, ChainConditionedTemporalEncoding
from bridgegraph.models.coldstart import ColdStartHandler


class BridgeGraphModel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        num_classes: int = 2,
        num_heads: int = 4,
        num_bridges: int = 11,
        ablation: str = "full",
        d_t: int = 64,
        coldstart_handler: ColdStartHandler | None = None,
    ):
        super().__init__()
        self.ablation = ablation
        self.hidden_dim = hidden_dim
        self.coldstart_handler = coldstart_handler

        use_ccte = ablation != "no-ccte"
        self.ccte = ChainConditionedTemporalEncoding(d_t=d_t) if use_ccte else None
        ccte_dim = d_t if self.ccte is not None else 0
        self.input_proj = nn.Linear(in_dim + ccte_dim, hidden_dim)

        use_btmp = ablation not in {"no-btmp", "coldstart-only"}
        self.btmp1 = (
            BridgeTypedMessagePassing(hidden_dim, hidden_dim, num_heads, num_bridges)
            if use_btmp
            else None
        )
        self.btmp2 = (
            BridgeTypedMessagePassing(hidden_dim, hidden_dim, num_heads, num_bridges)
            if use_btmp
            else None
        )

        classifier_in_dim = hidden_dim * 3 if use_btmp else hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes),
        )

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_bridge: torch.Tensor,
        timestamps: torch.Tensor | None = None,
        chain_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if timestamps is None:
            timestamps = torch.zeros(x.size(0), device=x.device, dtype=torch.float32)
        if chain_id is None:
            chain_id = torch.zeros(x.size(0), device=x.device, dtype=torch.long)

        h = x
        if self.ccte is not None:
            h = torch.cat([h, self.ccte(timestamps, chain_id).to(dtype=x.dtype)], dim=-1)
        h0 = F.relu(self.input_proj(h))

        if self.btmp1 is None or self.btmp2 is None:
            return h0
        h1 = self.btmp1(h0, edge_index, edge_type, edge_bridge)
        h2 = self.btmp2(h1, edge_index, edge_type, edge_bridge)
        return torch.cat([h0, h1, h2], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_bridge: torch.Tensor,
        timestamps: torch.Tensor | None = None,
        chain_id: torch.Tensor | None = None,
        coldstart_mask: torch.Tensor | None = None,
        coldstart_scores: dict | None = None,
    ) -> torch.Tensor:
        embeddings = self.encode(x, edge_index, edge_type, edge_bridge, timestamps, chain_id)

        if coldstart_mask is not None and coldstart_mask.any() and coldstart_scores is not None:
            logits = self.classifier(embeddings)
            anomaly_prob = torch.zeros(x.size(0), device=logits.device, dtype=logits.dtype)
            frame_node_ids = getattr(self, "_node_ids", None)
            if frame_node_ids is not None:
                for idx, nid in enumerate(frame_node_ids):
                    key = str(nid)
                    if key in coldstart_scores:
                        anomaly_prob[idx] = float(coldstart_scores[key])
            anomaly_prob = anomaly_prob.clamp(1e-6, 1.0 - 1e-6)
            coldstart_logits = torch.stack(
                [torch.log1p(-anomaly_prob), torch.log(anomaly_prob)],
                dim=-1,
            )
            if logits.size(1) != 2:
                raise ValueError("cold-start fusion requires binary classification logits")
            mask_expanded = coldstart_mask.unsqueeze(-1).float()
            return logits * (1 - mask_expanded) + coldstart_logits * mask_expanded

        return self.classifier(embeddings)
