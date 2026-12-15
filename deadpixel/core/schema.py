
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class ImageRecord:
    image_id: str
    relative_path: str
    split: str
    label: Optional[str]

    content_sha256: str
    file_size_bytes: int

    width: Optional[int]
    height: Optional[int]
    image_format: Optional[str]
    mode: Optional[str]

    status: str
    error: Optional[str] = None


@dataclass
class DatasetManifest:
    schema_version: str
    dataset_name: str
    image_count: int
    valid_count: int
    invalid_count: int
    records: list[ImageRecord]

    def to_dict(self) -> dict:
        return asdict(self)
