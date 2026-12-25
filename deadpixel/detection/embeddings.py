from pathlib import Path

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from torch import nn


class ResNetEmbedder:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)

        # Load pretrained ResNet-18
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)

        # Remove the final classification layer
        model.fc = nn.Identity()

        self.model = model.to(self.device)
        self.model.eval()

        # Use the preprocessing expected by pretrained weights
        self.preprocess = weights.transforms()

    def extract(self, image_path: str | Path) -> torch.Tensor:
        """Extract a 512-dimensional embedding from an image."""

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor = self.preprocess(image).unsqueeze(0)

        tensor = tensor.to(self.device)

        with torch.inference_mode():
            embedding = self.model(tensor)

        return embedding.squeeze(0).cpu()