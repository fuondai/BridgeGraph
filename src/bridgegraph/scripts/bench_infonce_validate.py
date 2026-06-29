import argparse

import torch
import torch.nn.functional as F

from bridgegraph.experiment import _sample_xccl_pairs, model_embeddings, train_torch_method
from bridgegraph.scripts.common import add_dataset_args, load_dataset, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_args(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    dataset = load_dataset(args)
    result = train_torch_method(dataset, "bridgegraph", seed=args.seed, epochs=args.epochs, hidden_dim=args.hidden_dim)
    if result.model is None:
        raise ValueError("bridgegraph training did not return a model")
    embeddings = model_embeddings(result.model, dataset)
    h_u, h_v, negatives = _sample_xccl_pairs(dataset)
    if h_u is None:
        raise ValueError("dataset contains no cross-chain positive pairs")
    pos_sim = F.cosine_similarity(embeddings[h_u], embeddings[h_v], dim=-1)
    neg_bank = embeddings[negatives]
    neg_sim = torch.mm(embeddings[h_u], neg_bank.T).mean(dim=1)
    write_json(
        args.out,
        {
            "positive_similarity_mean": float(pos_sim.mean()),
            "negative_similarity_mean": float(neg_sim.mean()),
            "identity_margin_mean": float((pos_sim - neg_sim).mean()),
            "positive_pairs": int(h_u.numel()),
            "negative_bank": int(negatives.numel()),
        },
    )


if __name__ == "__main__":
    main()
