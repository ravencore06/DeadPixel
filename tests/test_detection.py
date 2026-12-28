from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw

from deadpixel.core.dataset import scan_dataset
from deadpixel.detection.embedding_based import detect_embedding_matches
from deadpixel.detection.hash_based import detect_hash_matches
from deadpixel.detection.similarity import cosine_similarity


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


class StubEmbedder:
    def __init__(self, vectors_by_name: dict[str, list[float]]):
        self.vectors_by_name = vectors_by_name

    def extract(self, image_path: str | Path) -> torch.Tensor:
        name = Path(image_path).name
        return torch.tensor(self.vectors_by_name[name], dtype=torch.float32)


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

    create_image(root / "train" / "cat" / "cat1.png", "red")
    create_image(root / "test" / "cat" / "cat2.png", "blue")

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

    create_image(root / "train" / "cat" / "cat1.png", pattern="rectangle")
    create_image(root / "test" / "dog" / "dog1.png", pattern="diagonal")

    manifest = scan_dataset(root)

    results = detect_hash_matches(
        manifest,
        root,
        method="phash",
        threshold=8,
    )

    assert len(results) == 1
    assert results[0]["is_match"] is False


def test_hash_detector_validation_errors(tmp_path):
    root = tmp_path / "dataset"
    create_image(root / "train" / "cat" / "cat1.png")
    manifest = scan_dataset(root)

    with pytest.raises(ValueError, match="Method must be"):
        detect_hash_matches(manifest, root, method="md5")

    with pytest.raises(ValueError, match="negative"):
        detect_hash_matches(manifest, root, method="phash", threshold=-1)


def test_cosine_similarity_values_and_shape_validation():
    vec_a = torch.tensor([1.0, 0.0, 0.0])
    vec_b = torch.tensor([1.0, 0.0, 0.0])
    vec_ortho = torch.tensor([0.0, 1.0, 0.0])
    vec_bad = torch.tensor([1.0, 0.0])

    assert cosine_similarity(vec_a, vec_b) == pytest.approx(1.0)
    assert cosine_similarity(vec_a, vec_ortho) == pytest.approx(0.0)

    with pytest.raises(ValueError, match="same shape"):
        cosine_similarity(vec_a, vec_bad)


def test_embedding_detector_matches_and_validates(tmp_path):
    root = tmp_path / "dataset"

    create_image(root / "train" / "cat" / "train_cat.png")
    create_image(root / "train" / "dog" / "train_dog.png")
    create_image(root / "test" / "cat" / "test_match.png")
    create_image(root / "test" / "dog" / "test_other.png")

    manifest = scan_dataset(root)

    embedder = StubEmbedder(
        {
            "train_cat.png": [1.0, 0.0],
            "train_dog.png": [0.0, 1.0],
            "test_match.png": [0.99, 0.14],
            "test_other.png": [0.0, 1.0],
        }
    )

    results = detect_embedding_matches(manifest, root, embedder, threshold=0.95)

    # 2 train x 2 test = 4 cross-split pairs (same-split pairs excluded)
    assert len(results) == 4
    matches = {(r["path_1"], r["path_2"]): r["is_match"] for r in results}
    assert matches[("test/cat/test_match.png", "train/cat/train_cat.png")] is True
    assert matches[("test/dog/test_other.png", "train/dog/train_dog.png")] is True
    assert matches[("test/cat/test_match.png", "train/dog/train_dog.png")] is False

    with pytest.raises(ValueError, match="-1.0 and 1.0"):
        detect_embedding_matches(manifest, root, embedder, threshold=1.5)
