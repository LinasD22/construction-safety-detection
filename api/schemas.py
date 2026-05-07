"""Pydantic schemas describing the public API contract."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class DetectionSchema(BaseModel):
    label: str = Field(..., description="Class label predicted by the model.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence.")
    bbox: List[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Bounding box [x_min, y_min, x_max, y_max] in pixels.",
    )


class DetectionResponse(BaseModel):
    detections: List[DetectionSchema]
    image_width: int
    image_height: int
    inference_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
