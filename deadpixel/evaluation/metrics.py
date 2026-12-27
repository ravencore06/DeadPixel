
def calculate_metrics(
    predictions: list[dict],
    ground_truth: list[dict],
) -> dict:
    """Calculate binary classification metrics for image pairs."""

    def pair_key(record, first_key, second_key):
        return tuple(sorted((
            record[first_key],
            record[second_key],
        )))

    # Detect the ground-truth schema.
    if ground_truth and "image_id_1" in ground_truth[0]:
        actual_labels = {
            pair_key(record, "image_id_1", "image_id_2"):
                record["is_leakage"]
            for record in ground_truth
        }

        predicted_labels = {
            pair_key(record, "image_id_1", "image_id_2"):
                record["is_match"]
            for record in predictions
        }

        unknown_pairs = set(predicted_labels) - set(actual_labels)
        if unknown_pairs:
            raise ValueError(
                f"Predictions contain {len(unknown_pairs)} "
                "pairs absent from ground truth."
            )

        tp = sum(
            actual_labels[key] and predicted_labels.get(key, False)
            for key in actual_labels
        )
        fp = sum(
            not actual_labels[key] and predicted_labels.get(key, False)
            for key in actual_labels
        )
        fn = sum(
            actual_labels[key] and not predicted_labels.get(key, False)
            for key in actual_labels
        )
        tn = sum(
            not actual_labels[key] and not predicted_labels.get(key, False)
            for key in actual_labels
        )

    else:
        # Backward compatibility with positive-only ground truth.
        actual_pairs = {
            pair_key(record, "source_image_id", "contaminated_image_id")
            for record in ground_truth
            if record["is_leakage"]
        }

        predicted_pairs = {
            pair_key(record, "image_id_1", "image_id_2")
            for record in predictions
            if record["is_match"]
        }

        tp = len(actual_pairs & predicted_pairs)
        fp = len(predicted_pairs - actual_pairs)
        fn = len(actual_pairs - predicted_pairs)
        tn = None

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = (
        tn / (tn + fp) if tn is not None and tn + fp else 0.0
    )
    accuracy = (
        (tp + tn) / (tp + tn + fp + fn)
        if tn is not None and tp + tn + fp + fn else None
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy,
        "f1_score": f1,
    }
