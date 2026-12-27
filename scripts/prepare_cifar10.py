
import pickle
import random
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "datasets" / "cifar10" / "cifar-10-batches-py"
OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "cifar10_subset"

TRAIN_PER_CLASS = 100
TEST_PER_CLASS = 20
SEED = 42


def load_pickle(path):
    with path.open("rb") as file:
        return pickle.load(file, encoding="bytes")


def get_value(data, key):
    return data[key.encode("utf-8")]


def load_batches(batch_paths):
    images = []
    labels = []

    for batch_path in batch_paths:
        batch = load_pickle(batch_path)

        images.append(get_value(batch, "data"))
        labels.extend(get_value(batch, "labels"))

    images = np.concatenate(images, axis=0)
    images = images.reshape(-1, 3, 32, 32)
    images = images.transpose(0, 2, 3, 1)

    return images, labels


def export_split(images, labels, class_names, split, count):
    rng = random.Random(SEED)

    print(f"\n{split.upper()} export:")

    for class_id, class_name in enumerate(class_names):
        indices = [
            index
            for index, label in enumerate(labels)
            if label == class_id
        ]

        selected = rng.sample(indices, count)

        output_dir = OUTPUT_ROOT / split / class_name
        output_dir.mkdir(parents=True, exist_ok=True)

        for index in selected:
            image = Image.fromarray(images[index])
            image.save(output_dir / f"{class_name}_{index:05d}.png")

        print(f"{class_name}: {len(selected)}")


def main():
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"{OUTPUT_ROOT} already exists. "
            "Move or remove it before creating a fresh subset."
        )

    metadata = load_pickle(DATA_ROOT / "batches.meta")
    class_names = [
        name.decode("utf-8")
        for name in get_value(metadata, "label_names")
    ]

    train_paths = [
        DATA_ROOT / f"data_batch_{index}"
        for index in range(1, 6)
    ]

    test_paths = [DATA_ROOT / "test_batch"]

    train_images, train_labels = load_batches(train_paths)
    test_images, test_labels = load_batches(test_paths)

    export_split(
        train_images, train_labels,
        class_names, "train", TRAIN_PER_CLASS
    )

    export_split(
        test_images, test_labels,
        class_names, "test", TEST_PER_CLASS
    )

    print("\nSubset preparation complete!")
    print("Training images:", TRAIN_PER_CLASS * len(class_names))
    print("Testing images:", TEST_PER_CLASS * len(class_names))
    print("Total images:", (TRAIN_PER_CLASS + TEST_PER_CLASS) * len(class_names))
    print("Output:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
