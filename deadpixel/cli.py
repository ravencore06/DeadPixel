
import argparse
import json
from pathlib import Path

from deadpixel.core.dataset import scan_dataset


def main():
    parser = argparse.ArgumentParser(
        prog="deadpixel",
        description="Computer vision dataset analysis framework",
    )

    parser.add_argument(
        "dataset",
        help="Path to the dataset directory",
    )

    parser.add_argument(
        "--output",
        default="results/manifest.json",
        help="Path to save the JSON manifest",
    )

    args = parser.parse_args()

    manifest = scan_dataset(args.dataset)

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            manifest.to_dict(),
            file,
            indent=2,
        )

    print("\nDEADPIXEL - Dataset Analysis")
    print("-" * 40)
    print(f"Dataset:       {manifest.dataset_name}")
    print(f"Total images:  {manifest.image_count}")
    print(f"Valid images:  {manifest.valid_count}")
    print(f"Invalid images:{manifest.invalid_count}")
    print("-" * 40)
    print(f"Manifest saved: {output_path.resolve()}")


if __name__ == "__main__":
    main()
