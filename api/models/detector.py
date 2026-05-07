"""Detector model wrapper.

This is the single place you should edit to plug in your real model
(e.g. a YOLO checkpoint, a PyTorch model, an ONNX runtime session, ...).

The rest of the API depends only on the public interface of `Detector`:
    detector = Detector()       # cheap, called once at startup
    result   = detector.predict(image)   # PIL.Image -> DetectionResult

Keep heavy initialisation inside `__init__` (or `load`) so it runs once
when the FastAPI app starts, not on every request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from PIL import Image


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
    """Wrapper around the underlying ML model.

    Replace the body of `__init__` and `predict` with your real model
    code. The example implementation returns a deterministic dummy
    detection so the API and Streamlit app are runnable end-to-end before
    the model is wired in.
    """

    def __init__(self, weights_path: Optional[str | Path] = None) -> None:
        self.weights_path = Path(weights_path) if weights_path else None
        self._model = self._load()

    def _load(self):
        """Load the underlying model. Replace with real loading code.

        Example for Ultralytics YOLO:

            from ultralytics import YOLO
            return YOLO(self.weights_path or "yolov8n.pt")
        """
        return None

    def predict(self, image: Image.Image) -> DetectionResult:
        """Run inference on a single PIL image.

        Replace this body with calls into your real model. The function
        must return a `DetectionResult` so the API contract stays stable.
        """
        import time

        start = time.perf_counter()

        width, height = image.size

        # ---- Replace this block with real inference ----------------------
        # Example for Ultralytics YOLO:
        #
        #     results = self._model.predict(image, verbose=False)[0]
        #     detections = [
        #         Detection(
        #             label=self._model.names[int(box.cls)],
        #             confidence=float(box.conf),
        #             bbox=box.xyxy[0].tolist(),
        #         )
        #         for box in results.boxes
        #     ]
        detections = [
            Detection(
                label="hardhat",
                confidence=0.92,
                bbox=[
                    width * 0.30,
                    height * 0.15,
                    width * 0.55,
                    height * 0.45,
                ],
            ),
            Detection(
                label="vest",
                confidence=0.81,
                bbox=[
                    width * 0.25,
                    height * 0.45,
                    width * 0.65,
                    height * 0.85,
                ],
            ),
        ]
        # ------------------------------------------------------------------

        inference_ms = (time.perf_counter() - start) * 1000.0

        return DetectionResult(
            detections=detections,
            image_width=width,
            image_height=height,
            inference_ms=inference_ms,
        )
