
from pathlib import Path

from torchvision.datasets import CIFAR10

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "datasets" / "cifar10"
OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "cifar10_subset"

TRAIN_PER_CLASS = 100
TEST_PER_CLASS = 20

train_dataset = CIFAR10(
    root=DATA_ROOT,
    train=True,
    download=False,
)

test_dataset = CIFAR10(
    root=DATA_ROOT,
    train=False,
    download=False,
)


def export_split(dataset, split, images_per_class):
    counts = {name: 0 for name in dataset.classes}

    for index, (image, label) in enumerate(dataset):
        class_name = dataset.classes[label]

        if counts[class_name] >= images_per_class:
            continue

        output_dir = OUTPUT_ROOT / split / class_name
        output_dir.mkdir(parents=True, exist_ok=True)

        image.save(output_dir / f"{class_name}_{index:05d}.png")
        counts[class_name] += 1

        if all(count == images_per_class for count in counts.values()):
            break

    print(f"\n{split.upper()} export:")
    for class_name, count in counts.items():
        print(f"{class_name}: {count}")


if __name__ == "__main__":
    export_split(train_dataset, "train", TRAIN_PER_CLASS)
    export_split(test_dataset, "test", TEST_PER_CLASS)

    print("\nTotal exported images:", 
          TRAIN_PER_CLASS * 10 + TEST_PER_CLASS * 10)
    print("Output:", OUTPUT_ROOT)
