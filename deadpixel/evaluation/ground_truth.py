from itertools import combinations
from pathlib import Path

from deadpixel.core.schema import DatasetManifest
from deadpixel.contamination.ground_truth import load_ground_truth


def build_ground_truth_pairs(
    manifest: DatasetManifest,
    ground_truth_path: str | Path,
) -> list[dict]:
    """Build complete cross-split pair labels for a controlled experiment."""

    records = load_ground_truth(ground_truth_path)

    image_ids = {
        record.relative_path: record.image_id
        for record in manifest.records
        if record.status == "ok"
    }

    positive_pairs = set()

    for record in records:
        source_path = record["source_path"]
        contaminated_path = record["contaminated_path"]

        if source_path not in image_ids or contaminated_path not in image_ids:
            raise ValueError(
                f"Ground-truth image not found: "
                f"{source_path} or {contaminated_path}"
            )

        if record["is_leakage"]:
            positive_pairs.add(
                tuple(sorted((
                    image_ids[source_path],
                    image_ids[contaminated_path],
                )))
            )

    labelled_pairs = []

    valid_records = [
        record for record in manifest.records
        if record.status == "ok"
    ]

    for first, second in combinations(valid_records, 2):
        if first.split == second.split:
            continue

        key = tuple(sorted((first.image_id, second.image_id)))

        labelled_pairs.append({
            "image_id_1": first.image_id,
            "image_id_2": second.image_id,
            "is_leakage": key in positive_pairs,
        })

    return labelled_pairs