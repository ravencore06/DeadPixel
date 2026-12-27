
from deadpixel.core.dataset import scan_dataset
from deadpixel.detection.embeddings import ResNetEmbedder
from deadpixel.detection.embedding_based import detect_embedding_matches

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
root = PROJECT_ROOT / "results" / "experiment_002"

manifest = scan_dataset(root)
embedder = ResNetEmbedder()

results = detect_embedding_matches(
    manifest,
    root,
    embedder,
    threshold=0.95,
)

for record in results:
    print(
        "{} vs {} | similarity={:.4f} | match={}".format(
            record["path_1"],
            record["path_2"],
            record["similarity"],
            record["is_match"],
        )
    )
