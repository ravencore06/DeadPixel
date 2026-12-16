
import hashlib


def create_pair_record(
    source_image_id: str,
    contaminated_image_id: str,
    source_path: str,
    contaminated_path: str,
    source_split: str,
    target_split: str,
    contamination_type: str,
    transformation: str | None = None,
    transformation_params: dict | None = None,
    is_leakage: bool = True,
) -> dict:
    """Create a reproducible ground-truth record."""

    identity = (
        f"{source_image_id}:{contaminated_image_id}"
    )

    pair_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:16]

    return {
        "pair_id": pair_id,
        "source_image_id": source_image_id,
        "contaminated_image_id": contaminated_image_id,
        "source_path": source_path,
        "contaminated_path": contaminated_path,
        "source_split": source_split,
        "target_split": target_split,
        "contamination_type": contamination_type,
        "transformation": transformation,
        "transformation_params": transformation_params or {},
        "is_leakage": is_leakage,
    }
