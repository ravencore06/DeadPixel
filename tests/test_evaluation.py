import pytest
from PIL import Image

from deadpixel.contamination.generator import inject_contamination
from deadpixel.contamination.ground_truth import save_ground_truth
from deadpixel.core.dataset import scan_dataset
from deadpixel.evaluation.ground_truth import build_ground_truth_pairs


def create_image(path, color="red"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path)


def test_build_ground_truth_pairs_cross_split(tmp_path):
    root = tmp_path / "dataset"
    train_cat = root / "train" / "cat" / "cat1.png"
    train_dog = root / "train" / "dog" / "dog1.png"
    test_dog = root / "test" / "dog" / "dog2.png"

    create_image(train_cat, color="red")
    create_image(train_dog, color="blue")
    create_image(test_dog, color="green")

    inject_contamination(train_cat, root, root, transformation="exact")

    manifest = scan_dataset(root)
    pairs = build_ground_truth_pairs(manifest, root / "ground_truth.json")

    # 2 train images x 2 test images = 4 cross-split pairs
    assert len(pairs) == 4
    positives = [pair for pair in pairs if pair["is_leakage"]]
    negatives = [pair for pair in pairs if not pair["is_leakage"]]
    assert len(positives) == 1
    assert len(negatives) == 3


def test_build_ground_truth_pairs_missing_image_raises(tmp_path):
    root = tmp_path / "dataset"
    create_image(root / "train" / "cat" / "cat1.png")
    create_image(root / "test" / "cat" / "cat2.png")

    gt_path = root / "ground_truth.json"
    save_ground_truth(
        [
            {
                "source_path": "train/cat/cat1.png",
                "contaminated_path": "test/cat/missing.png",
                "is_leakage": True,
            }
        ],
        gt_path,
    )

    manifest = scan_dataset(root)
    with pytest.raises(ValueError, match="Ground-truth image not found"):
        build_ground_truth_pairs(manifest, gt_path)
