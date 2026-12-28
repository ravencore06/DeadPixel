import pytest
from PIL import Image

from deadpixel.contamination.generator import inject_contamination
from deadpixel.contamination.ground_truth import load_ground_truth


def create_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 100), color="red").save(path)


def test_exact_duplicate_generation(tmp_path):
    dataset = tmp_path / "original"
    output = tmp_path / "contaminated"

    source = dataset / "train" / "cat" / "cat1.png"
    create_image(source)

    record = inject_contamination(
        source,
        dataset,
        output,
        transformation="exact",
    )

    generated = output / "test" / "cat" / "cat1__exact.png"

    assert generated.exists()
    assert source.read_bytes() == generated.read_bytes()
    assert record["is_leakage"] is True
    assert record["contamination_type"] == "exact_duplicate"


def test_transformed_duplicate_generation(tmp_path):
    dataset = tmp_path / "original"
    output = tmp_path / "contaminated"

    source = dataset / "train" / "cat" / "cat1.png"
    create_image(source)

    original_bytes = source.read_bytes()

    record = inject_contamination(
        source,
        dataset,
        output,
        transformation="crop",
    )

    generated = output / "test" / "cat" / "cat1__crop.png"

    assert generated.exists()
    assert source.read_bytes() == original_bytes
    assert record["transformation"] == "crop"
    assert record["is_leakage"] is True
    with Image.open(generated) as img:
        assert img.size == (80, 80)


@pytest.mark.parametrize(
    ("transformation", "expected_ext", "expected_size"),
    [
        ("resize", ".png", (75, 75)),
        ("rotate", ".png", None),
        ("brightness", ".png", (100, 100)),
        ("jpeg_compression", ".jpg", (100, 100)),
    ],
)
def test_all_supported_transformations(
    tmp_path,
    transformation,
    expected_ext,
    expected_size,
):
    dataset = tmp_path / "original"
    output = tmp_path / "contaminated"
    source = dataset / "train" / "cat" / "cat1.png"
    create_image(source)

    record = inject_contamination(
        source,
        dataset,
        output,
        transformation=transformation,
    )

    generated = output / "test" / "cat" / f"cat1__{transformation}{expected_ext}"
    assert generated.exists()
    assert record["contamination_type"] == "transformed_duplicate"
    with Image.open(generated) as img:
        if expected_size is not None:
            assert img.size == expected_size
        else:
            assert img.width > 100 and img.height > 100


def test_ground_truth_is_saved(tmp_path):
    dataset = tmp_path / "original"
    output = tmp_path / "contaminated"

    source = dataset / "train" / "cat" / "cat1.png"
    create_image(source)

    inject_contamination(
        source,
        dataset,
        output,
        transformation="exact",
    )

    records = load_ground_truth(
        output / "ground_truth.json"
    )

    assert len(records) == 1
    assert records[0]["source_split"] == "train"
    assert records[0]["target_split"] == "test"
    assert records[0]["is_leakage"] is True


def test_multiple_contaminations_are_tracked(tmp_path):
    dataset = tmp_path / "original"
    output = tmp_path / "contaminated"

    source = dataset / "train" / "cat" / "cat1.png"
    create_image(source)

    inject_contamination(
        source, dataset, output, transformation="exact"
    )

    inject_contamination(
        source, dataset, output, transformation="crop"
    )

    records = load_ground_truth(
        output / "ground_truth.json"
    )

    assert len(records) == 2
    assert records[0]["pair_id"] == "pair_0001"
    assert records[1]["pair_id"] == "pair_0002"


def test_contamination_validation_errors(tmp_path):
    dataset = tmp_path / "original"
    output = tmp_path / "contaminated"
    source = dataset / "train" / "cat" / "cat1.png"
    create_image(source)

    with pytest.raises(ValueError, match="Unsupported transformation"):
        inject_contamination(source, dataset, output, transformation="blur")

    with pytest.raises(FileNotFoundError):
        inject_contamination(
            dataset / "train" / "cat" / "missing.png",
            dataset,
            output,
        )

    inject_contamination(source, dataset, output, transformation="exact")
    with pytest.raises(FileExistsError):
        inject_contamination(source, dataset, output, transformation="exact")
