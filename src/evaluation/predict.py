"""Single-image prediction with any trained classifier (used by `python -m src.cli predict`)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from PIL import Image

from src.models.registry import LoadedClassifier


@dataclass
class Prediction:
    rank: int
    class_index: int
    class_name: str
    probability: float

    def as_dict(self) -> dict:
        return asdict(self)


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


class Predictor:
    """Applies the model's own evaluation preprocessing, then returns the top-k classes."""

    def __init__(self, classifier: LoadedClassifier, names: list[str]):
        self.classifier = classifier
        self.names = names
        self.device = next(classifier.model.parameters()).device

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 5) -> list[Prediction]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self.classifier.model.eval()
        tensor = self.classifier.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        probabilities = self.classifier.model(tensor).float().softmax(dim=1)[0]
        values, indices = probabilities.topk(min(top_k, probabilities.numel()))
        return [Prediction(rank=rank, class_index=int(index), class_name=self.names[int(index)],
                           probability=float(value))
                for rank, (value, index) in enumerate(zip(values.tolist(), indices.tolist()), start=1)]
