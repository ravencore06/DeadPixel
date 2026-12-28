import json
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import imagehash
import torch
import torch.nn.functional as F
from PIL import Image

from deadpixel.contamination.ground_truth import load_ground_truth
from deadpixel.core.dataset import scan_dataset
from deadpixel.detection.embeddings import ResNetEmbedder
from deadpixel.evaluation.ground_truth import build_ground_truth_pairs
from deadpixel.evaluation.metrics import calculate_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET = PROJECT_ROOT / "results" / "cifar10_experiment_001"
OUTPUT = PROJECT_ROOT / "results" / "cifar10_benchmark"

PHASH_THRESHOLDS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24]
RESNET_THRESHOLDS = [0.99, 0.98, 0.95, 0.92, 0.90, 0.88, 0.85, 0.80, 0.75, 0.70]


def pair_key(id_1: str, id_2: str) -> tuple[str, str]:
    return (id_1, id_2) if id_1 <= id_2 else (id_2, id_1)


def summarize_transformation_hits(
    matched_keys: set[tuple[str, str]],
    gt_pairs_raw: list[dict],
) -> dict[str, dict[str, int]]:
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for pair in gt_pairs_raw:
        key = pair_key(pair["source_image_id"], pair["contaminated_image_id"])
        transformation = pair["transformation"]
        counts[transformation][1] += 1
        if key in matched_keys:
            counts[transformation][0] += 1
    return {
        transformation: {"detected": tp, "total": total}
        for transformation, (tp, total) in sorted(counts.items())
    }


def evaluate_phash_thresholds(
    valid_records: list,
    dataset_root: Path,
    ground_truth: list[dict],
    gt_pairs_raw: list[dict],
    thresholds: list[int],
) -> tuple[list[dict], dict[str, list[int]]]:
    start = time.perf_counter()
    hashes = {}
    for record in valid_records:
        with Image.open(dataset_root / record.relative_path) as image:
            hashes[record.image_id] = imagehash.phash(image.convert("RGB"))

    gt_by_key = {
        pair_key(p["source_image_id"], p["contaminated_image_id"]): p["transformation"]
        for p in gt_pairs_raw
        if p["is_leakage"]
    }

    cross_pairs = []
    transformation_distances: dict[str, list[int]] = defaultdict(list)

    for first, second in combinations(valid_records, 2):
        if first.split == second.split:
            continue
        distance = int(hashes[first.image_id] - hashes[second.image_id])
        key = pair_key(first.image_id, second.image_id)
        cross_pairs.append((first.image_id, second.image_id, key, distance))
        if key in gt_by_key:
            transformation_distances[gt_by_key[key]].append(distance)

    hash_compute_seconds = round(time.perf_counter() - start, 3)

    sweep_results = []
    for threshold in thresholds:
        matches = [
            {
                "image_id_1": id_1,
                "image_id_2": id_2,
                "is_match": True,
            }
            for id_1, id_2, _, distance in cross_pairs
            if distance <= threshold
        ]
        matched_keys = {key for _, _, key, distance in cross_pairs if distance <= threshold}
        metrics = calculate_metrics(matches, ground_truth)
        sweep_results.append(
            {
                "method": "phash",
                "threshold": threshold,
                "detected_matches": len(matches),
                "hash_compute_seconds": hash_compute_seconds,
                **metrics,
                "by_transformation": summarize_transformation_hits(matched_keys, gt_pairs_raw),
            }
        )

    return sweep_results, dict(sorted(transformation_distances.items()))


def evaluate_resnet_thresholds(
    valid_records: list,
    dataset_root: Path,
    ground_truth: list[dict],
    gt_pairs_raw: list[dict],
    thresholds: list[float],
) -> tuple[list[dict], dict[str, list[float]]]:
    start = time.perf_counter()
    embedder = ResNetEmbedder(device="cpu")

    train_records = [r for r in valid_records if r.split == "train"]
    test_records = [r for r in valid_records if r.split != "train"]

    train_embs = torch.stack(
        [embedder.extract(dataset_root / r.relative_path) for r in train_records]
    )
    test_embs = torch.stack(
        [embedder.extract(dataset_root / r.relative_path) for r in test_records]
    )

    train_norm = F.normalize(train_embs, p=2, dim=1)
    test_norm = F.normalize(test_embs, p=2, dim=1)
    sim_matrix = train_norm @ test_norm.T

    embed_compute_seconds = round(time.perf_counter() - start, 3)

    gt_by_key = {
        pair_key(p["source_image_id"], p["contaminated_image_id"]): p["transformation"]
        for p in gt_pairs_raw
        if p["is_leakage"]
    }

    transformation_similarities: dict[str, list[float]] = defaultdict(list)
    for i, train_rec in enumerate(train_records):
        for j, test_rec in enumerate(test_records):
            key = pair_key(train_rec.image_id, test_rec.image_id)
            if key in gt_by_key:
                transformation_similarities[gt_by_key[key]].append(
                    float(sim_matrix[i, j].item())
                )

    sweep_results = []
    for threshold in thresholds:
        hit_indices = (sim_matrix >= threshold).nonzero(as_tuple=False)
        matches = []
        matched_keys = set()
        for idx in hit_indices.tolist():
            i, j = idx
            id_1 = train_records[i].image_id
            id_2 = test_records[j].image_id
            matches.append(
                {
                    "image_id_1": id_1,
                    "image_id_2": id_2,
                    "is_match": True,
                }
            )
            matched_keys.add(pair_key(id_1, id_2))

        metrics = calculate_metrics(matches, ground_truth)
        sweep_results.append(
            {
                "method": "resnet18",
                "threshold": threshold,
                "detected_matches": len(matches),
                "embed_compute_seconds": embed_compute_seconds,
                **metrics,
                "by_transformation": summarize_transformation_hits(matched_keys, gt_pairs_raw),
            }
        )

    return sweep_results, dict(sorted(transformation_similarities.items()))


def summarize_distributions(values_by_transformation: dict[str, list[float | int]]) -> dict:
    summary = {}
    for transformation, vals in values_by_transformation.items():
        sorted_vals = sorted(vals)
        n = len(sorted_vals)
        median = (
            sorted_vals[n // 2]
            if n % 2 == 1
            else (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2
        )
        summary[transformation] = {
            "count": n,
            "min": round(float(min(sorted_vals)), 4),
            "median": round(float(median), 4),
            "max": round(float(max(sorted_vals)), 4),
            "values": [round(float(v), 4) if isinstance(v, float) else v for v in sorted_vals],
        }
    return summary


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Scanning dataset...")
    manifest = scan_dataset(DATASET)
    valid_records = [r for r in manifest.records if r.status == "ok"]
    ground_truth = build_ground_truth_pairs(manifest, DATASET / "ground_truth.json")
    gt_pairs_raw = load_ground_truth(DATASET / "ground_truth.json")

    print("Evaluating pHash thresholds...")
    phash_results, phash_dists = evaluate_phash_thresholds(
        valid_records, DATASET, ground_truth, gt_pairs_raw, PHASH_THRESHOLDS
    )

    print("Evaluating ResNet-18 thresholds on CPU...")
    resnet_results, resnet_sims = evaluate_resnet_thresholds(
        valid_records, DATASET, ground_truth, gt_pairs_raw, RESNET_THRESHOLDS
    )

    # Verify parity with existing benchmark_summary.json at default thresholds
    benchmark_path = OUTPUT / "benchmark_summary.json"
    if benchmark_path.exists():
        with benchmark_path.open("r", encoding="utf-8") as f:
            benchmark_by_method = {row["method"]: row for row in json.load(f)}

        phash_default = next(r for r in phash_results if r["threshold"] == 8)
        resnet_default = next(r for r in resnet_results if r["threshold"] == 0.95)
        for name, current, ref in [
            ("phash (t=8)", phash_default, benchmark_by_method["phash"]),
            ("resnet18 (t=0.95)", resnet_default, benchmark_by_method["resnet18"]),
        ]:
            for key in ("true_positives", "false_positives", "false_negatives"):
                if current[key] != ref[key]:
                    raise AssertionError(
                        f"Parity mismatch for {name} on {key}: {current[key]} != {ref[key]}"
                    )
        print("Verified exact parity with benchmark_summary.json at default thresholds.")

    payload = {
        "dataset": str(DATASET.relative_to(PROJECT_ROOT).as_posix()),
        "image_count": manifest.image_count,
        "evaluation_pairs": len(ground_truth),
        "positive_pairs": sum(1 for p in ground_truth if p["is_leakage"]),
        "phash": phash_results,
        "resnet18": resnet_results,
        "distributions": {
            "phash_hamming_distance": summarize_distributions(phash_dists),
            "resnet18_cosine_similarity": summarize_distributions(resnet_sims),
        },
    }

    output_file = OUTPUT / "threshold_sensitivity.json"
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\npHash Threshold Sensitivity:")
    print(f"{'Thresh':>6} | {'TP':>3} | {'FP':>5} | {'FN':>3} | {'Prec':>6} | {'Rec':>6} | {'F1':>6}")
    for row in phash_results:
        print(
            f"{row['threshold']:>6} | {row['true_positives']:>3} | "
            f"{row['false_positives']:>5} | {row['false_negatives']:>3} | "
            f"{row['precision']:>6.4f} | {row['recall']:>6.4f} | {row['f1_score']:>6.4f}"
        )

    print("\nResNet-18 Threshold Sensitivity:")
    print(f"{'Thresh':>6} | {'TP':>3} | {'FP':>5} | {'FN':>3} | {'Prec':>6} | {'Rec':>6} | {'F1':>6}")
    for row in resnet_results:
        print(
            f"{row['threshold']:>6.2f} | {row['true_positives']:>3} | "
            f"{row['false_positives']:>5} | {row['false_negatives']:>3} | "
            f"{row['precision']:>6.4f} | {row['recall']:>6.4f} | {row['f1_score']:>6.4f}"
        )

    print(f"\nSaved threshold sensitivity results to: {output_file}")


if __name__ == "__main__":
    main()
