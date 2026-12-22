
from PIL import Image

from deadpixel.core.dataset import scan_dataset
from deadpixel.detection.hash_based import detect_hash_matches


from PIL import Image, ImageDraw


def create_image(path, color="red", pattern="rectangle"):
    path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.new("RGB", (100, 100), color=color)
    draw = ImageDraw.Draw(image)

    if pattern == "rectangle":
        draw.rectangle((10, 10, 40, 40), fill="white")
        draw.ellipse((55, 55, 90, 90), fill="black")

    elif pattern == "diagonal":
        draw.line((0, 0, 100, 100), fill="white", width=10)
        draw.line((100, 0, 0, 100), fill="black", width=10)

    elif pattern == "stripes":
        for x in range(0, 100, 20):
            draw.rectangle((x, 0, x + 9, 100), fill="white")

    image.save(path)


def test_sha256_detects_exact_duplicates(tmp_path):
    root = tmp_path / "dataset"

    create_image(root / "train" / "cat" / "cat1.png")
    create_image(root / "test" / "cat" / "cat2.png")

    manifest = scan_dataset(root)

    results = detect_hash_matches(
        manifest,
        root,
        method="sha256",
    )

    assert len(results) == 1
    assert results[0]["is_match"] is True


def test_sha256_rejects_different_images(tmp_path):
    root = tmp_path / "dataset"

    create_image(
        root / "train" / "cat" / "cat1.png",
        "red",
    )

    create_image(
        root / "test" / "cat" / "cat2.png",
        "blue",
    )

    manifest = scan_dataset(root)

    results = detect_hash_matches(
        manifest,
        root,
        method="sha256",
    )

    assert results[0]["is_match"] is False


def test_phash_detects_identical_images(tmp_path):
    root = tmp_path / "dataset"

    create_image(root / "train" / "cat" / "cat1.png")
    create_image(root / "test" / "cat" / "cat2.png")

    manifest = scan_dataset(root)

    results = detect_hash_matches(
        manifest,
        root,
        method="phash",
    )

    assert results[0]["is_match"] is True
    assert results[0]["distance"] == 0


def test_detector_skips_same_split_pairs(tmp_path):
    root = tmp_path / "dataset"

    create_image(root / "train" / "cat" / "cat1.png")
    create_image(root / "train" / "cat" / "cat2.png")

    manifest = scan_dataset(root)

    results = detect_hash_matches(
        manifest,
        root,
        method="sha256",
    )

    assert len(results) == 0


def test_phash_rejects_different_visual_patterns(tmp_path):
    root = tmp_path / "dataset"

    create_image(
        root / "train" / "cat" / "cat1.png",
        pattern="rectangle",
    )

    create_image(
        root / "test" / "dog" / "dog1.png",
        pattern="diagonal",
    )

    manifest = scan_dataset(root)

    results = detect_hash_matches(
        manifest,
        root,
        method="phash",
        threshold=8,
    )

    assert len(results) == 1
    assert results[0]["is_match"] is False
