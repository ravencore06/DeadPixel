
from pathlib import Path

from PIL import Image, ImageEnhance

def transform_image(
    source_path: str | Path,
    output_path: str | Path,
    transformation: str,
) -> None:
    """Apply a controlled transformation and save the resulting image."""

    source_path = Path(source_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(source_path) as original:
        image = original.convert("RGB")

    if transformation == "crop":
        width, height = image.size
        left = int(width * 0.1)
        top = int(height * 0.1)
        right = int(width * 0.9)
        bottom = int(height * 0.9)

        image = image.crop((left, top, right, bottom))

    elif transformation == "resize":
        width, height = image.size
        image = image.resize(
            (max(1, int(width * 0.75)), max(1, int(height * 0.75))),
            Image.Resampling.LANCZOS,
        )

    elif transformation == "rotate":
        image = image.rotate(10, expand=True)

    elif transformation == "brightness":
        image = ImageEnhance.Brightness(image).enhance(1.4)

    elif transformation == "jpeg_compression":
        image.save(output_path, format="JPEG", quality=70)
        return

    else:
        raise ValueError(
            f"Unsupported transformation: {transformation}"
        )

    image.save(output_path, format="PNG")