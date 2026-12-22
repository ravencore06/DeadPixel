
from itertools import combinations
from pathlib import Path

import imagehash
from PIL import Image

from deadpixel.core.schema import DatasetManifest


def detect_hash_matches(
    manifest: DatasetManifest,
    dataset_root: str | Path,
    method: str = "sha256",
    threshold: int = 8,
) -> list[dict]:
    """
    Detect matching images across different dataset splits.

    Methods:
        sha256: Detect exact file duplicates.
        phash: Detect perceptually similar images.
    """

    if method not in {"sha256", "phash"}:
        raise ValueError(
            "Method must be either 'sha256' or 'phash'."
        )

    if threshold < 0:
        raise ValueError("Threshold cannot be negative.")

    dataset_root = Path(dataset_root)

    valid_records = [
        record
        for record in manifest.records
        if record.status == "ok"
    ]

    image_hashes = {}

    # Step 1: Calculate or retrieve hashes for each image.
    for record in valid_records:

        if method == "sha256":
            image_hashes[record.image_id] = record.content_sha256

        else:
            image_path = dataset_root / record.relative_path

            with Image.open(image_path) as image:
                image_hashes[record.image_id] = imagehash.phash(
                    image.convert("RGB")
                )

    results = []

    # Step 2: Generate pairs of images.
    for first, second in combinations(valid_records, 2):

        # We only care about cross-split comparisons.
        if first.split == second.split:
            continue

        first_hash = image_hashes[first.image_id]
        second_hash = image_hashes[second.image_id]

        # Step 3: Compare hashes.
        if method == "sha256":
            is_match = first_hash == second_hash
            distance = 0 if is_match else None

        else:
            distance = first_hash - second_hash
            is_match = distance <= threshold

        # Step 4: Store the comparison result.
        results.append({
            "image_id_1": first.image_id,
            "image_id_2": second.image_id,
            "path_1": first.relative_path,
            "path_2": second.relative_path,
            "split_1": first.split,
            "split_2": second.split,
            "method": method,
            "distance": distance,
            "is_match": is_match,
        })

    return results
