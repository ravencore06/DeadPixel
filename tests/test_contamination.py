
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
    assert generated.read_bytes() != original_bytes
    assert record["transformation"] == "crop"
    assert record["is_leakage"] is True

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