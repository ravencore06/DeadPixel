
import hashlib
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from deadpixel.core.schema import DatasetManifest, ImageRecord


SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

SUPPORTED_SPLITS = {
    "train",
    "test",
    "val",
    "validation",
}


def calculate_sha256(path: Path) -> str:
    """Calculate SHA-256 without loading the entire file into memory."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def create_image_id(split: str, relative_path: str) -> str:
    """Generate a stable ID based on dataset location."""
    identity = f"{split}/{relative_path}".replace("\\", "/")

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


def inspect_image(path: Path):
    """Validate an image and extract its metadata."""
    with Image.open(path) as image:
        image.verify()

    with Image.open(path) as image:
        image.load()

        return (
            image.width,
            image.height,
            image.format,
            image.mode,
        )


def scan_dataset(root: str | Path) -> DatasetManifest:
    """Scan a split-based image dataset and generate a manifest."""

    root = Path(root).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {root}"
        )

    if not root.is_dir():
        raise NotADirectoryError(
            f"Expected a directory: {root}"
        )

    split_dirs = sorted(
        directory
        for directory in root.iterdir()
        if directory.is_dir()
        and directory.name.lower() in SUPPORTED_SPLITS
    )

    if not split_dirs:
        raise ValueError(
            "No supported dataset splits found. "
            "Expected train/, test/ or val/ directories."
        )

    records = []

    for split_dir in split_dirs:
        split = split_dir.name.lower()

        image_paths = sorted(
            path
            for path in split_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        for path in image_paths:
            relative_path = path.relative_to(root).as_posix()

            class_relative_path = path.relative_to(split_dir)

            label = (
                class_relative_path.parts[0]
                if len(class_relative_path.parts) > 1
                else None
            )

            image_id = create_image_id(
                split,
                path.relative_to(split_dir).as_posix(),
            )

            content_hash = calculate_sha256(path)
            file_size = path.stat().st_size

            try:
                width, height, image_format, mode = inspect_image(path)

                record = ImageRecord(
                    image_id=image_id,
                    relative_path=relative_path,
                    split=split,
                    label=label,
                    content_sha256=content_hash,
                    file_size_bytes=file_size,
                    width=width,
                    height=height,
                    image_format=image_format,
                    mode=mode,
                    status="ok",
                )

            except (
                OSError,
                ValueError,
                UnidentifiedImageError,
            ) as error:

                record = ImageRecord(
                    image_id=image_id,
                    relative_path=relative_path,
                    split=split,
                    label=label,
                    content_sha256=content_hash,
                    file_size_bytes=file_size,
                    width=None,
                    height=None,
                    image_format=None,
                    mode=None,
                    status="unreadable",
                    error=str(error),
                )

            records.append(record)

    valid_count = sum(
        record.status == "ok" for record in records
    )

    return DatasetManifest(
        schema_version="1.0",
        dataset_name=root.name,
        image_count=len(records),
        valid_count=valid_count,
        invalid_count=len(records) - valid_count,
        records=records,
    )
