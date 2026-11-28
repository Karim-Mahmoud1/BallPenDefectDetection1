"""HTTP client for the trained FastAPI defect-detection model."""

from __future__ import annotations

import os
from pathlib import Path

import requests


API_URL = os.environ.get("BALLPEN_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_TIMEOUT = float(os.environ.get("BALLPEN_API_TIMEOUT", "10"))


def classify(image_path: str | Path) -> dict:
    """Send a camera frame to the trained model and return its prediction."""
    path = Path(image_path)
    with path.open("rb") as image_file:
        response = requests.post(
            f"{API_URL}/predict",
            files={"file": (path.name, image_file, "image/png")},
            timeout=API_TIMEOUT,
        )
    response.raise_for_status()
    result = response.json()
    if not {"label", "confidence", "model_version"}.issubset(result):
        raise ValueError("The vision API returned an incomplete prediction")
    return result
