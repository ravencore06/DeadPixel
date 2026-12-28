import json
import sys

import pytest
from PIL import Image

from deadpixel.cli import main as cli_main
from deadpixel.core.dataset import scan_dataset


def create_image(path, color="red"):
    path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.new("RGB", (100, 100), color=color)
    image.save(path)


def test_dataset_scanning(tmp_path):
    root = tmp_path / "sample_dataset"

    create_image(root / "train" / "cat" / "cat1.png")
    create_image(root / "train" / "dog" / "dog1.png")
    create_image(root / "test" / "cat" / "cat2.png")

    manifest = scan_dataset(root)

    assert manifest.image_count == 3
    assert manifest.valid_count == 3
    assert manifest.invalid_count == 0


def test_identical_files_have_same_hash(tmp_path):
    root = tmp_path / "sample_dataset"

    create_image(root / "train" / "cat" / "cat1.png")
    create_image(root / "test" / "cat" / "cat2.png")

    manifest = scan_dataset(root)

    first, second = manifest.records

    assert first.content_sha256 == second.content_sha256
    assert first.image_id != second.image_id


def test_unreadable_image_is_recorded(tmp_path):
    root = tmp_path / "sample_dataset"

    broken_file = root / "train" / "cat" / "broken.png"
    broken_file.parent.mkdir(parents=True)
    broken_file.write_bytes(b"not a valid image")

    manifest = scan_dataset(root)

    assert manifest.image_count == 1
    assert manifest.invalid_count == 1
    assert manifest.records[0].status == "unreadable"
    assert manifest.records[0].error is not None


def test_manifest_is_serializable(tmp_path):
    root = tmp_path / "sample_dataset"

    create_image(root / "train" / "cat" / "cat1.png")

    manifest = scan_dataset(root)

    serialized = json.dumps(manifest.to_dict())
    restored = json.loads(serialized)

    assert restored["image_count"] == 1
    assert restored["records"][0]["status"] == "ok"


def test_scan_dataset_validation_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_dataset(tmp_path / "missing")

    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hello", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        scan_dataset(file_path)

    empty_root = tmp_path / "empty_dataset"
    empty_root.mkdir()
    with pytest.raises(ValueError, match="No supported dataset splits"):
        scan_dataset(empty_root)


def test_cli_generates_manifest(tmp_path, monkeypatch):
    root = tmp_path / "sample_dataset"
    output = tmp_path / "out" / "manifest.json"
    create_image(root / "train" / "cat" / "cat1.png")

    monkeypatch.setattr(
        sys,
        "argv",
        ["deadpixel", str(root), "--output", str(output)],
    )
    cli_main()

    assert output.exists()
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["dataset_name"] == "sample_dataset"
    assert data["image_count"] == 1
    assert data["valid_count"] == 1
