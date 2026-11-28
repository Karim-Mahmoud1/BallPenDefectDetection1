"""Persistent local log of the vision station's per-pen inspections."""

from __future__ import annotations

import sqlite3
from pathlib import Path


class VisionDB:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else Path(__file__).resolve().parent / "vision.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path, timeout=10) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS vision_inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pen_serial INTEGER NOT NULL,
                    image_path TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    model_version TEXT NOT NULL,
                    is_defective INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def insert(
        self,
        *,
        pen_serial: int,
        image_path: str | Path,
        predicted_label: str,
        confidence: float,
        model_version: str,
    ) -> int:
        """Save an inspection and return its database row ID."""
        with sqlite3.connect(self.db_path, timeout=10) as connection:
            cursor = connection.execute(
                """
                INSERT INTO vision_inspections
                    (pen_serial, image_path, predicted_label, confidence,
                     model_version, is_defective)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(pen_serial),
                    str(image_path),
                    predicted_label,
                    float(confidence),
                    model_version,
                    int(predicted_label != "ok"),
                ),
            )
            return int(cursor.lastrowid)
