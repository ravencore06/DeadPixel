
import random
from pathlib import Path

from deadpixel.contamination.generator import inject_contamination


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "results" / "cifar10_experiment_001"
OUTPUT_ROOT = DATASET_ROOT

TRANSFORMATIONS = [
    "exact",
    "crop",
    "resize",
    "jpeg_compression",
]

SEED = 42


def main():
    rng = random.Random(SEED)

    for class_dir in sorted((DATASET_ROOT / "train").iterdir()):
        if not class_dir.is_dir():
            continue

        candidates = sorted(class_dir.glob("*.png"))

        if not candidates:
            raise RuntimeError(f"No training images found in {class_dir}")

        source_image = rng.choice(candidates)

        print(f"\nClass: {class_dir.name}")
        print(f"Source: {source_image.name}")

        for transformation in TRANSFORMATIONS:
            record = inject_contamination(
                source_image=source_image,
                dataset_root=DATASET_ROOT,
                output_root=OUTPUT_ROOT,
                transformation=transformation,
            )

            print(
                f"  {transformation}: "
                f"{record['contaminated_path']}"
            )

    print("\nExperiment generation complete!")
    print("Expected injected pairs:", 40)


if __name__ == "__main__":
    main()
