"""Application settings, loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Settings:
    app_name: str = "Construction Safety Detection API"
    app_version: str = "0.1.0"
    weights_path: Optional[str] = os.getenv("MODEL_WEIGHTS_PATH")
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "15"))


settings = Settings()
