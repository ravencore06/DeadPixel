import json
import time
from pathlib import Path

from deadpixel.core.dataset import scan_dataset
from deadpixel.detection.embedding_based import detect_embedding_matches
from deadpixel.detection.embeddings import ResNetEmbedder
from deadpixel.detection.hash_based import detect_hash_matches
from deadpixel.evaluation.ground_truth import build_ground_truth_pairs
from deadpixel.evaluation.metrics import calculate_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET = PROJECT_ROOT / "results" / "cifar10_experiment_001"
OUTPUT = PROJECT_ROOT / "results" / "cifar10_benchmark"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Scanning dataset...")
    manifest = scan_dataset(DATASET)

    print("Building ground-truth labels...")
    ground_truth = build_ground_truth_pairs(
        manifest,
        DATASET / "ground_truth.json",
    )

    print(f"Images: {manifest.image_count}")
    print(f"Evaluation pairs: {len(ground_truth)}")
    print(f"Positive pairs: {sum(p['is_leakage'] for p in ground_truth)}")

    experiments = []

    def evaluate(name, predictions, elapsed, threshold):
        matches = [p for p in predictions if p["is_match"]]
        metrics = calculate_metrics(matches, ground_truth)

        result = {
            "method": name,
            "threshold": threshold,
            "runtime_seconds": round(elapsed, 3),
            "detected_matches": len(matches),
            **metrics,
        }

        experiments.append(result)

        with (OUTPUT / f"{name}_matches.json").open("w", encoding="utf-8") as f:
            json.dump(matches, f, indent=2)

        print(f"\n{name.upper()}")
        print(f"Runtime: {elapsed:.2f}s")
        print(f"Detected matches: {len(matches)}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1: {metrics['f1_score']:.4f}")

    print("\nRunning SHA-256...")
    start = time.perf_counter()
    predictions = detect_hash_matches(manifest, DATASET, method="sha256")
    evaluate("sha256", predictions, time.perf_counter() - start, "exact")

    print("\nRunning pHash...")
    start = time.perf_counter()
    predictions = detect_hash_matches(manifest, DATASET, method="phash", threshold=8)
    evaluate("phash", predictions, time.perf_counter() - start, 8)

    print("\nLoading ResNet-18...")
    start = time.perf_counter()
    embedder = ResNetEmbedder(device="cpu")
    predictions = detect_embedding_matches(
        manifest, DATASET, embedder, threshold=0.95
    )
    evaluate("resnet18", predictions, time.perf_counter() - start, 0.95)

    with (OUTPUT / "benchmark_summary.json").open("w", encoding="utf-8") as f:
        json.dump(experiments, f, indent=2)

    print("\nBenchmark complete.")
    print(f"Results saved in: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
