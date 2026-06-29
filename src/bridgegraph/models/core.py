import math

import torch
import torch.nn as nn
import torch.nn.functional as F


EDGE_TYPES = ["tx", "lm", "bm", "ps", "rq", "if", "lc"]
CHAIN_IDS = ["eth", "bsc", "polygon", "arbitrum", "avalanche", "solana"]
CHAIN_TO_INDEX = {name: i for i, name in enumerate(CHAIN_IDS)}
CHAIN_BLOCK_INTERVALS = torch.tensor([12.0, 3.0, 2.0, 0.25, 2.0, 0.4])


class ChainConditionedTemporalEncoding(nn.Module):
    def __init__(self, d_t: int = 64):
        super().__init__()
        if d_t % 2 != 0:
            raise ValueError("d_t must be even")
        self.d_t = d_t
        freqs = torch.logspace(0.0, math.log2(10.0), d_t // 2, base=2.0)
        self.register_buffer("omega", freqs)
        self.register_buffer("tau_values", CHAIN_BLOCK_INTERVALS.clone())
        base_selector = torch.zeros(d_t // 2)
        base_selector[0] = 1.0
        self.register_buffer("base_selector", base_selector)
        self.alpha = nn.Parameter(torch.tensor(0.8))

    def forward(self, timestamps: torch.Tensor, chain: torch.Tensor | str) -> torch.Tensor:
        device = timestamps.device
        output_dtype = timestamps.dtype if timestamps.is_floating_point() else torch.float32
        if isinstance(chain, str):
            if chain not in CHAIN_TO_INDEX:
                raise KeyError(f"unknown chain: {chain}")
            chain_idx = torch.full_like(timestamps, CHAIN_TO_INDEX[chain], dtype=torch.long, device=device)
        else:
            chain_idx = chain.to(device=device, dtype=torch.long)
            if chain_idx.ndim == 0:
                chain_idx = chain_idx.expand_as(timestamps)

        timestamps64 = timestamps.to(device=device, dtype=torch.float64)
        tau_c = self.tau_values.to(device=device, dtype=torch.float64)[chain_idx.clamp(0, len(CHAIN_IDS) - 1)]
        alpha = self.alpha.clamp(0.0, 1.0).to(dtype=torch.float64)
        scale = tau_c.unsqueeze(-1) ** (-alpha)
        base = timestamps64.unsqueeze(-1) * self.omega.to(device=device, dtype=torch.float64)
        chain_scaled = base * scale
        selector = self.base_selector.to(device=device, dtype=torch.float64)
        scaled_t = base * selector + chain_scaled * (1.0 - selector)
        return torch.cat([torch.sin(scaled_t), torch.cos(scaled_t)], dim=-1).to(dtype=output_dtype)


class BridgeTypedMessagePassing(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 4, num_bridges: int = 11):
        super().__init__()
        if out_dim % num_heads != 0:
            raise ValueError("out_dim must be divisible by num_heads")
        self.output_dim = out_dim
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads

        for relation in EDGE_TYPES:
            self.register_parameter(f"beta_{relation}", nn.Parameter(torch.randn(in_dim) * 0.01))
            self.register_module(f"W_{relation}", nn.Linear(in_dim * 3, out_dim, bias=False))
            self.register_module(f"bias_{relation}", nn.Linear(in_dim, num_heads, bias=False))

        self.phi_b = nn.Embedding(num_bridges, in_dim)
        self.q_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.k_proj = nn.Linear(in_dim, out_dim, bias=False)

    @property
    def out_dim(self) -> int:
        return self.output_dim

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_bridge: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return torch.zeros(h.size(0), self.out_dim, device=h.device, dtype=h.dtype)

        src, dst = edge_index[0], edge_index[1]
        num_nodes = h.size(0)
        h_out = torch.zeros(num_nodes, self.out_dim, device=h.device, dtype=h.dtype)
        agg_count = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)

        for relation_idx, relation in enumerate(EDGE_TYPES):
            relation_mask = edge_type == relation_idx
            if not relation_mask.any():
                continue

            relation_src = src[relation_mask]
            relation_dst = dst[relation_mask]
            bridge_idx = edge_bridge[relation_mask]

            beta = getattr(self, f"beta_{relation}").to(h.device)
            linear = getattr(self, f"W_{relation}").to(h.device)
            bias_layer = getattr(self, f"bias_{relation}").to(h.device)

            bridge_emb = self.phi_b(bridge_idx)
            message_input = torch.cat([h[relation_src], beta.expand(len(relation_src), -1), bridge_emb], dim=-1)
            messages = linear(message_input)

            q = self.q_proj(h[relation_dst]).view(-1, self.num_heads, self.head_dim)
            k = self.k_proj(h[relation_src]).view(-1, self.num_heads, self.head_dim)
            scores = (q * k).sum(dim=-1) / math.sqrt(self.head_dim)
            scores = scores + bias_layer(bridge_emb)
            weights = self._destination_softmax(scores, relation_dst, num_nodes)

            values = messages.view(-1, self.num_heads, self.head_dim)
            attended = (weights.unsqueeze(-1) * values).reshape(-1, self.out_dim)
            relation_out = torch.zeros(num_nodes, self.out_dim, device=h.device, dtype=h.dtype)
            relation_out.index_add_(0, relation_dst, attended)

            counts = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)
            counts.index_add_(0, relation_dst, torch.ones_like(relation_dst, dtype=h.dtype))
            nonzero = counts > 0
            h_out[nonzero] += relation_out[nonzero]
            agg_count += counts

        nonzero = agg_count > 0
        h_out[nonzero] = F.relu(h_out[nonzero] / agg_count[nonzero].unsqueeze(-1))
        return h_out

    @staticmethod
    def _destination_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
        index = dst.unsqueeze(-1).expand(-1, scores.size(1))
        max_per_dst = torch.full(
            (num_nodes, scores.size(1)),
            -torch.inf,
            device=scores.device,
            dtype=scores.dtype,
        )
        max_per_dst.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)
        exp_scores = torch.exp(scores - max_per_dst[dst])
        denom = torch.zeros_like(max_per_dst)
        denom.index_add_(0, dst, exp_scores)
        return exp_scores / denom[dst].clamp_min(1e-12)


class CrossChainContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, h_u: torch.Tensor, h_v: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        if h_u.numel() == 0 or h_v.numel() == 0:
            raise ValueError("positive pairs must be non-empty")
        if negatives.numel() == 0:
            raise ValueError("negative bank must be non-empty")
        h_u = F.normalize(h_u, p=2, dim=-1)
        h_v = F.normalize(h_v, p=2, dim=-1)
        negatives = F.normalize(negatives, p=2, dim=-1)

        pos_sim = (h_u * h_v).sum(dim=-1) / self.temperature
        neg_sim = (h_u.unsqueeze(1) * negatives).sum(dim=-1) / self.temperature
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, labels)
