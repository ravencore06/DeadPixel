
import json
from pathlib import Path
from collections import defaultdict

root = Path("results/cifar10_experiment_001")
results = Path("results/cifar10_benchmark")

with (root / "ground_truth.json").open() as f:
    ground_truth = json.load(f)["pairs"]

methods = ["sha256", "phash", "resnet18"]

for method in methods:
    with (results / f"{method}_matches.json").open() as f:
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

    print(f"\n{method.upper()}")
    for transformation, (tp, total) in sorted(counts.items()):
        print(f"{transformation:20} {tp}/{total} detected")
