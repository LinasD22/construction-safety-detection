"""YOLO detector wrapper used by the FastAPI service."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from PIL import Image
from ultralytics import YOLO


@dataclass
class Detection:
    """A single detected object."""

    label: str
    confidence: float
    # Bounding box in absolute pixel coordinates: [x_min, y_min, x_max, y_max]
    bbox: List[float]


@dataclass
class DetectionResult:
    """The full result returned by the detector for one image."""

    detections: List[Detection] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0
    inference_ms: float = 0.0


class Detector:
    """Wrapper around the trained construction-safety YOLO model."""

    def __init__(self, weights_path: Optional[str | Path] = None) -> None:
        if weights_path is None:
            from api.config import settings

            weights_path = settings.weights_path
        self.weights_path = Path(weights_path) if weights_path else None
        self._model = self._load()

    def _load(self) -> YOLO:
        """Load the trained checkpoint once when the API starts."""
        if self.weights_path is None:
            raise ValueError("MODEL_WEIGHTS_PATH is not configured.")
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {self.weights_path}. "
                "Train the model with `python train_yolo.py` first."
            )
        return YOLO(str(self.weights_path))

    def predict(self, image: Image.Image) -> DetectionResult:
        """Run inference on a single PIL image."""
        import time

        start = time.perf_counter()
        width, height = image.size

        result = self._model.predict(image, verbose=False)[0]
        names = self._model.names
        detections = [
            Detection(
                label=str(names[int(box.cls)]),
                confidence=float(box.conf),
                bbox=[float(coord) for coord in box.xyxy[0].tolist()],
            )
            for box in result.boxes
        ]

        inference_ms = (time.perf_counter() - start) * 1000.0

        return DetectionResult(
            detections=detections,
            image_width=width,
            image_height=height,
            inference_ms=inference_ms,
        )
