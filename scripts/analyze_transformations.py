import json
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "results" / "cifar10_experiment_001"
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "cifar10_benchmark"


def analyze_transformations(
    dataset_root: Path = DEFAULT_DATASET,
    results_root: Path = DEFAULT_RESULTS,
) -> dict[str, dict[str, tuple[int, int]]]:
    with (dataset_root / "ground_truth.json").open("r", encoding="utf-8") as f:
        ground_truth = json.load(f)["pairs"]

    methods = ["sha256", "phash", "resnet18"]
    summary: dict[str, dict[str, tuple[int, int]]] = {}

    for method in methods:
        with (results_root / f"{method}_matches.json").open("r", encoding="utf-8") as f:
            predictions = json.load(f)

        detected = {
            tuple(sorted((p["image_id_1"], p["image_id_2"])))
            for p in predictions
        }

        counts = defaultdict(lambda: [0, 0])

        for pair in ground_truth:
            key = tuple(sorted((
                pair["source_image_id"],
                pair["contaminated_image_id"],
            )))

            transformation = pair["transformation"]
            counts[transformation][1] += 1

            if key in detected:
                counts[transformation][0] += 1

        summary[method] = {
            transformation: (tp, total)
            for transformation, (tp, total) in sorted(counts.items())
        }

    return summary


def main() -> None:
    summary = analyze_transformations()
    for method, counts in summary.items():
        print(f"\n{method.upper()}")
        for transformation, (tp, total) in counts.items():
            print(f"{transformation:20} {tp}/{total} detected")


if __name__ == "__main__":
    main()
