def calculate_metrics(
    predictions: list[dict],
    ground_truth: list[dict],
) -> dict:
    """Calculate binary classification metrics for labelled image pairs."""

    def pair_key(image_id_1, image_id_2):
        return tuple(sorted((image_id_1, image_id_2)))

    actual_pairs = {
        pair_key(
            record["image_id_1"],
            record["image_id_2"],
        )
        for record in ground_truth
        if record["is_leakage"]
    }

    predicted_pairs = {
        pair_key(
            record["image_id_1"],
            record["image_id_2"],
        )
        for record in predictions
        if record["is_match"]
    }

    all_pairs = {
        pair_key(
            record["image_id_1"],
            record["image_id_2"],
        )
        for record in ground_truth
    }

    true_positives = len(actual_pairs & predicted_pairs)
    false_positives = len(predicted_pairs & (all_pairs - actual_pairs))
    false_negatives = len(actual_pairs - predicted_pairs)
    true_negatives = len((all_pairs - actual_pairs) - predicted_pairs)

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives else 0.0
    )

    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_negatives": true_negatives,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
    }