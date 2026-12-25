import torch
import torch.nn.functional as F


def cosine_similarity(
    embedding_a: torch.Tensor,
    embedding_b: torch.Tensor,
) -> float:
    """Calculate cosine similarity between two image embeddings."""

    if embedding_a.shape != embedding_b.shape:
        raise ValueError("Embeddings must have the same shape.")

    similarity = F.cosine_similarity(
        embedding_a.unsqueeze(0),
        embedding_b.unsqueeze(0),
    )

    return similarity.item()