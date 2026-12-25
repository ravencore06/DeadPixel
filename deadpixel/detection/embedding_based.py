from itertools import combinations
from pathlib import Path

from deadpixel.core.schema import DatasetManifest
from deadpixel.detection.embeddings import ResNetEmbedder
from deadpixel.detection.similarity import cosine_similarity


def detect_embedding_matches(
    manifest: DatasetManifest,
    dataset_root: str | Path,
    embedder: ResNetEmbedder,
    threshold: float = 0.95,
) -> list[dict]:
    """Detect visually similar images across different dataset splits."""

    if not -1.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between -1.0 and 1.0.")

    valid_records = [
        record for record in manifest.records
        if record.status == "ok"
    ]

    embeddings = {}

    # Extract each image embedding only once.
    for record in valid_records:
        image_path = Path(dataset_root) / record.relative_path
        embeddings[record.image_id] = embedder.extract(image_path)

    results = []

    # Compare image pairs across different splits.
    for first, second in combinations(valid_records, 2):
        if first.split == second.split:
            continue

        similarity = cosine_similarity(
            embeddings[first.image_id],
            embeddings[second.image_id],
        )

        results.append({
            "image_id_1": first.image_id,
            "image_id_2": second.image_id,
            "path_1": first.relative_path,
            "path_2": second.relative_path,
            "split_1": first.split,
            "split_2": second.split,
            "method": "resnet18",
            "similarity": similarity,
            "is_match": similarity >= threshold,
        })

    return results