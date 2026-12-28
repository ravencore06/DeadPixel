import pytest

from deadpixel.evaluation.metrics import calculate_metrics


def test_perfect_detection():
    ground_truth = [
        {
            "source_image_id": "A",
            "contaminated_image_id": "B",
            "is_leakage": True,
        }
    ]

    predictions = [
        {
            "image_id_1": "A",
            "image_id_2": "B",
            "is_match": True,
        }
    ]

    result = calculate_metrics(predictions, ground_truth)

    assert result["true_positives"] == 1
    assert result["false_positives"] == 0
    assert result["false_negatives"] == 0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0


def test_missed_detection():
    ground_truth = [
        {
            "source_image_id": "A",
            "contaminated_image_id": "B",
            "is_leakage": True,
        }
    ]

    predictions = []

    result = calculate_metrics(predictions, ground_truth)

    assert result["true_positives"] == 0
    assert result["false_negatives"] == 1
    assert result["recall"] == 0.0


def test_false_positive():
    ground_truth = [
        {
            "source_image_id": "A",
            "contaminated_image_id": "B",
            "is_leakage": True,
        }
    ]

    predictions = [
        {
            "image_id_1": "A",
            "image_id_2": "C",
            "is_match": True,
        }
    ]

    result = calculate_metrics(predictions, ground_truth)

    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["precision"] == 0.0


def test_full_pair_schema_metrics_and_order_independence():
    ground_truth = [
        {"image_id_1": "A", "image_id_2": "B", "is_leakage": True},
        {"image_id_1": "A", "image_id_2": "C", "is_leakage": False},
        {"image_id_1": "D", "image_id_2": "B", "is_leakage": False},
        {"image_id_1": "D", "image_id_2": "C", "is_leakage": True},
    ]

    predictions = [
        {"image_id_1": "B", "image_id_2": "A", "is_match": True},
        {"image_id_1": "A", "image_id_2": "C", "is_match": True},
    ]

    result = calculate_metrics(predictions, ground_truth)

    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["true_negatives"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["specificity"] == 0.5
    assert result["accuracy"] == 0.5
    assert result["f1_score"] == 0.5


def test_full_pair_schema_rejects_unknown_pairs():
    ground_truth = [
        {"image_id_1": "A", "image_id_2": "B", "is_leakage": True},
    ]
    predictions = [
        {"image_id_1": "X", "image_id_2": "Y", "is_match": True},
    ]

    with pytest.raises(ValueError, match="absent from ground truth"):
        calculate_metrics(predictions, ground_truth)
