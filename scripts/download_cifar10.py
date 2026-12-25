
from pathlib import Path
from torchvision.datasets import CIFAR10

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "datasets" / "cifar10"

print("Downloading CIFAR-10...")

train_dataset = CIFAR10(
    root=DATA_ROOT,
    train=True,
    download=True,
)

test_dataset = CIFAR10(
    root=DATA_ROOT,
    train=False,
    download=True,
)

print("\nDownload complete!")
print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))
print("Classes:", train_dataset.classes)
