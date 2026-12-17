"""
User feedback storage for corrected Waldo locations.

This module provides functionality to store and retrieve user corrections
to AI-detected Waldo locations. Corrections are stored in JSON format
and integrated with the evaluation framework.

Usage:
    from evaluation.feedback import store_correction, load_corrections

    # Store a correction
    store_correction({
        "image_id": "img_123",
        "original_detection": {"x1": 100, "y1": 100, "x2": 200, "y2": 200, "confidence": 0.7},
        "corrected_detection": {"x1": 150, "y1": 120, "x2": 250, "y2": 220},
        "grid_cell": 7,
        "search_method": "q_learning_b"
    })

    # Load all corrections
    corrections = load_corrections()
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional


# Default storage location within the project
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEEDBACK_FILE = PROJECT_ROOT / "user_corrections.json"


def get_corrections_path() -> Path:
    """
    Returns the path to the corrections JSON file.
    Output/Post-Condition: Returns Path object for corrections storage
    """
    return FEEDBACK_FILE


def store_correction(
    image_id: str,
    original_detection: dict,
    corrected_detection: dict,
    grid_cell: int,
    search_method: str = "q_learning_b",
    user_id: Optional[str] = None,
) -> dict:
    """
    Store a user correction for a Waldo detection.
    Input/Pre-Condition: Valid detection data and grid cell (0-15 for 4x4 grid)
    Output/Post-Condition: Returns the stored correction record
    """
    # Load existing corrections
    corrections = load_corrections()

    # Create new correction record
    correction = {
        "id": f"corr_{len(corrections) + 1}",
        "image_id": image_id,
        "original_detection": original_detection,
        "corrected_detection": corrected_detection,
        "grid_cell": grid_cell,
        "search_method": search_method,
        "user_id": user_id or "anonymous",
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }

    # Append and save
    corrections.append(correction)
    save_corrections(corrections)

    return correction


def load_corrections() -> list:
    """
    Load all stored corrections from the JSON file.
    Input/Pre-Condition: Corrections file may or may not exist
    Output/Post-Condition: Returns list of correction records (empty if none)
    """
    if not FEEDBACK_FILE.exists():
        return []

    try:
        with open(FEEDBACK_FILE, "r") as f:
            data = json.load(f)
            return data.get("corrections", []) if isinstance(data, dict) else data
    except (json.JSONDecodeError, IOError):
        return []


def save_corrections(corrections: list) -> None:
    """
    Save all corrections to the JSON file.
    Input/Pre-Condition: List of correction records
    Output/Post-Condition: Updates the JSON file with new data
    """
    data = {"corrections": corrections, "version": "1.0"}

    with open(FEEDBACK_FILE, "w") as f:
        json.dump(data, f, indent=2)


def load_correction_by_id(correction_id: str) -> Optional[dict]:
    """
    Load a specific correction by its ID.
    Input/Pre-Condition: Valid correction ID
    Output/Post-Condition: Returns correction record or None if not found
    """
    corrections = load_corrections()
    for correction in corrections:
        if correction.get("id") == correction_id:
            return correction
    return None


def get_corrections_by_image(image_id: str) -> list:
    """
    Get all corrections for a specific image.
    Input/Pre-Condition: Valid image ID
    Output/Post-Condition: Returns list of corrections for that image
    """
    corrections = load_corrections()
    return [c for c in corrections if c.get("image_id") == image_id]


def get_corrections_by_search_method(search_method: str) -> list:
    """
    Get all corrections for a specific search method.
    Input/Pre-Condition: Valid search method name
    Output/Post-Condition: Returns list of corrections for that method
    """
    corrections = load_corrections()
    return [c for c in corrections if c.get("search_method") == search_method]


def clear_corrections() -> None:
    """
    Clear all stored corrections.
    Input/Pre-Condition: None
    Output/Post-Condition: Removes all corrections from storage
    """
    save_corrections([])


def get_correction_statistics() -> dict:
    """
    Get statistics about stored corrections.
    Input/Pre-Condition: None
    Output/Post-Condition: Returns summary statistics
    """
    corrections = load_corrections()

    if not corrections:
        return {
            "total_corrections": 0,
            "by_search_method": {},
            "by_grid_cell": {},
            "unique_images": 0
        }

    by_method = {}
    by_cell = {}
    images = set()

    for c in corrections:
        method = c.get("search_method", "unknown")
        cell = c.get("grid_cell", -1)

        by_method[method] = by_method.get(method, 0) + 1
        by_cell[cell] = by_cell.get(cell, 0) + 1
        images.add(c.get("image_id"))

    return {
        "total_corrections": len(corrections),
        "by_search_method": by_method,
        "by_grid_cell": by_cell,
        "unique_images": len(images)
    }