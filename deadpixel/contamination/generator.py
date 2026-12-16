
import shutil
from pathlib import Path

from deadpixel.core.dataset import create_image_id
from deadpixel.contamination.transformations import transform_image
from deadpixel.contamination.ground_truth import (
    load_ground_truth,
    save_ground_truth,
)

SUPPORTED_TRANSFORMATIONS = {
    "exact",
    "crop",
    "resize",
    "rotate",
    "brightness",
    "jpeg_compression",
}

def inject_contamination(
    source_image: str | Path,
    dataset_root: str | Path,
    output_root: str | Path,
    source_split: str = "train",
    target_split: str = "test",
    transformation: str = "exact",
) -> dict:
    """Create a contaminated copy without modifying the source dataset."""

    source_image = Path(source_image).resolve()
    dataset_root = Path(dataset_root).resolve()
    output_root = Path(output_root).resolve()

    if transformation not in SUPPORTED_TRANSFORMATIONS:
        raise ValueError(
            f"Unsupported transformation: {transformation}"
        )

    if not source_image.is_file():
        raise FileNotFoundError(source_image)

    try:
        relative_source = source_image.relative_to(dataset_root / source_split)
    except ValueError as error:
        raise ValueError(
            "Source image must be inside its declared source split."
        ) from error

    if len(relative_source.parts) < 2:
        raise ValueError(
            "Source image must be inside a class directory."
        )

    label = relative_source.parts[0]

    source_image_id = create_image_id(
        source_split,
        relative_source.as_posix(),
    )

    extension = (
        ".jpg" if transformation == "jpeg_compression"
        else ".png" if transformation != "exact"
        else source_image.suffix
    )

    filename = (
        f"{source_image.stem}__{transformation}{extension}"
    )

    target_directory = output_root / target_split / label
    target_directory.mkdir(parents=True, exist_ok=True)

    target_image = target_directory / filename

    if target_image.exists():
        raise FileExistsError(
            f"Generated image already exists: {target_image}"
        )

    if transformation == "exact":
        shutil.copy2(source_image, target_image)
    else:
        transform_image(
            source_image,
            target_image,
            transformation,
        )

    generated_relative = target_image.relative_to(
        output_root / target_split
    ).as_posix()

    generated_image_id = create_image_id(
        target_split,
        generated_relative,
    )

    ground_truth_path = output_root / "ground_truth.json"

    existing_records = (
        load_ground_truth(ground_truth_path)
        if ground_truth_path.exists()
        else []
    )

    record = {
        "pair_id": f"pair_{len(existing_records) + 1:04d}",
        "source_image_id": source_image_id,
        "contaminated_image_id": generated_image_id,
        "source_path": source_image.relative_to(dataset_root).as_posix(),
        "contaminated_path": (
            target_image.relative_to(output_root).as_posix()
        ),
        "source_split": source_split,
        "target_split": target_split,
        "contamination_type": (
            "exact_duplicate"
            if transformation == "exact"
            else "transformed_duplicate"
        ),
        "transformation": transformation,
        "is_leakage": True,
    }

    existing_records.append(record)
    save_ground_truth(existing_records, ground_truth_path)

    return record