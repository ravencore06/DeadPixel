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