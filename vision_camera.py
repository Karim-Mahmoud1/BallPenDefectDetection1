"""Small camera adapter that supplies frames from the synthetic dataset."""

from __future__ import annotations

import os
import random
from pathlib import Path


DATA_DIR = Path(
    os.environ.get("BALLPEN_DATA_DIR", str(Path(__file__).resolve().parent / "data" / "raw"))
).expanduser()
CLASSES = ("ok", "missing_cap", "ink_leak", "bent_body", "broken_tip")


def grab_frame() -> Path:
    """Return one synthetic inspection image from the generated dataset."""
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Camera dataset not found at {DATA_DIR}. Generate it with "
            "python data/generate_synthetic_data.py --out data/raw --n-per-class 400"
        )

    candidates = [
        image
        for label in CLASSES
        for image in (DATA_DIR / label).glob("*.png")
    ]
    if not candidates:
        raise FileNotFoundError(f"No PNG camera frames found in {DATA_DIR}")
    return random.choice(candidates)
