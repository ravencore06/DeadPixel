
from io import BytesIO

from PIL import Image, ImageEnhance


def apply_transformation(
    image: Image.Image,
    transformation: str,
) -> tuple[Image.Image, dict]:
    """
    Apply a deterministic transformation to an image.

    Returns:
        transformed_image, transformation_metadata
    """
    image = image.convert("RGB")
    width, height = image.size

    if transformation == "crop":
        # Remove 10% from each edge, then restore original dimensions.
        left = int(width * 0.1)
        top = int(height * 0.1)
        right = int(width * 0.9)
        bottom = int(height * 0.9)

        transformed = image.crop(
            (left, top, right, bottom)
        ).resize(
            (width, height),
            Image.Resampling.LANCZOS,
        )

        params = {"crop_fraction_per_edge": 0.1}

    elif transformation == "rotate":
        transformed = image.rotate(
            10,
            resample=Image.Resampling.BICUBIC,
            expand=False,
        )

        params = {"angle_degrees": 10}

    elif transformation == "resize":
        smaller = image.resize(
            (max(1, width // 2), max(1, height // 2)),
            Image.Resampling.LANCZOS,
        )

        transformed = smaller.resize(
            (width, height),
            Image.Resampling.LANCZOS,
        )

        params = {"scale_factor": 0.5}

    elif transformation == "brightness":
        transformed = ImageEnhance.Brightness(
            image
        ).enhance(1.3)

        params = {"brightness_factor": 1.3}

    elif transformation == "jpeg_compression":
        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=35,
        )

        buffer.seek(0)

        with Image.open(buffer) as compressed:
            transformed = compressed.convert("RGB")

        params = {"jpeg_quality": 35}

    else:
        raise ValueError(
            f"Unsupported transformation: {transformation}"
        )

    return transformed, params
