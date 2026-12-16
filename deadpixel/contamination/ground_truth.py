
import json
from pathlib import Path

def save_ground_truth(
    records: list[dict],
    output_path: str | Path,
) -> None:
    """Save contamination pair annotations as JSON."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "schema_version": "1.0",
        "pair_count": len(records),
        "pairs": records,
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

def load_ground_truth(
    input_path: str | Path,
) -> list[dict]:
    """Load contamination pair annotations."""

    with Path(input_path).open("r", encoding="utf-8") as file:
        data = json.load(file)

    return data["pairs"]