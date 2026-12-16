
from PIL import Image

from deadpixel.contamination.transformations import (
    apply_transformation,
)


def test_crop_transformation():
    image = Image.new("RGB", (100, 100), "red")

    transformed, params = apply_transformation(
        image,
        "crop",
    )

    assert transformed.size == (100, 100)
    assert params["crop_fraction_per_edge"] == 0.1


def test_rotation_transformation():
    image = Image.new("RGB", (100, 100), "blue")

    transformed, params = apply_transformation(
        image,
        "rotate",
    )

    assert transformed.size == (100, 100)
    assert params["angle_degrees"] == 10


def test_all_transformations():
    image = Image.new("RGB", (100, 100), "green")

    transformations = [
        "crop",
        "rotate",
        "resize",
        "brightness",
        "jpeg_compression",
    ]

    for name in transformations:
        transformed, params = apply_transformation(
            image,
            name,
        )

        assert transformed.size == (100, 100)
        assert isinstance(params, dict)


def test_invalid_transformation():
    image = Image.new("RGB", (100, 100), "red")

    try:
        apply_transformation(image, "invalid")
        assert False, "Expected ValueError"
    except ValueError:
        pass
