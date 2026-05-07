"""FastAPI entrypoint for the construction safety detection service."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from api.config import settings
from api.models import Detector
from api.schemas import DetectionResponse, DetectionSchema, HealthResponse

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.detector = Detector(weights_path=settings.weights_path)
    yield
    app.state.detector = None


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"name": settings.app_name, "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    detector = getattr(app.state, "detector", None)
    return HealthResponse(status="ok", model_loaded=detector is not None)


@app.post(
    "/detect",
    response_model=DetectionResponse,
    status_code=status.HTTP_200_OK,
    summary="Run safety-equipment detection on an uploaded image.",
)
async def detect(file: UploadFile = File(...)) -> DetectionResponse:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type '{file.content_type}'. "
            f"Expected one of: {sorted(ALLOWED_CONTENT_TYPES)}.",
        )

    raw = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large; limit is {settings.max_upload_mb} MB.",
        )

    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode the uploaded file as an image.",
        ) from exc

    detector: Detector = app.state.detector
    result = detector.predict(image)

    return DetectionResponse(
        detections=[
            DetectionSchema(
                label=d.label,
                confidence=d.confidence,
                bbox=d.bbox,
            )
            for d in result.detections
        ],
        image_width=result.image_width,
        image_height=result.image_height,
        inference_ms=round(result.inference_ms, 2),
    )
