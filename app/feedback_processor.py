"""
Feedback processor for mapping corrected Waldo locations to grid cells.

This module processes user corrections by:
1. Mapping corrected bounding boxes to grid cells
2. Calculating IoU between original and corrected detections
3. Generating feedback records for the evaluation framework
"""

import numpy as np
from typing import Optional, Tuple


# Grid configuration (must match rl_detector.py)
GRID_SIZE = 4
CELL_OVERLAP = 0.25


def cell_rects(width: float, height: float, grid: int = GRID_SIZE, overlap: float = CELL_OVERLAP) -> list:
    """
    Calculate grid cell rectangles for an image.
    Input/Pre-Condition: Image dimensions and grid configuration
    Output/Post-Condition: Returns list of (x1, y1, x2, y2) tuples for each cell
    """
    cell_width = width / grid
    cell_height = height / grid
    rects = []

    for row in range(grid):
        for col in range(grid):
            x0 = col * cell_width
            y0 = row * cell_height

            # Apply overlap to each cell
            x1 = max(0.0, x0 - overlap * cell_width)
            y1 = max(0.0, y0 - overlap * cell_height)
            x2 = min(width, x0 + cell_width + overlap * cell_width)
            y2 = min(height, y0 + cell_height + overlap * cell_height)

            rects.append((x1, y1, x2, y2))

    return rects


def box_center(box) -> Tuple[float, float]:
    """
    Calculate the center of a bounding box.
    Input/Pre-Condition: Box as tuple (x1, y1, x2, y2) or dict with x1, y1, x2, y2 keys
    Output/Post-Condition: Returns (cx, cy) center coordinates
    """
    if isinstance(box, dict):
        return (box["x1"] + box["x2"]) / 2.0, (box["y1"] + box["y2"]) / 2.0
    else:
        return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def calculate_iou(box1: dict, box2: dict) -> float:
    """
    Calculate Intersection over Union between two bounding boxes.
    Input/Pre-Condition: Two boxes with x1, y1, x2, y2 keys
    Output/Post-Condition: Returns IoU score between 0 and 1
    """
    x_left = max(box1["x1"], box2["x1"])
    y_top = max(box1["y1"], box2["y1"])
    x_right = min(box1["x2"], box2["x2"])
    y_bottom = min(box1["y2"], box2["y2"])

    intersection_width = max(0, x_right - x_left)
    intersection_height = max(0, y_bottom - y_top)
    intersection_area = intersection_width * intersection_height

    box1_width = max(0, box1["x2"] - box1["x1"])
    box1_height = max(0, box1["y2"] - box1["y1"])
    box1_area = box1_width * box1_height

    box2_width = max(0, box2["x2"] - box2["x1"])
    box2_height = max(0, box2["y2"] - box2["y1"])
    box2_area = box2_width * box2_height

    union_area = box1_area + box2_area - intersection_area

    if union_area == 0:
        return 0.0

    return intersection_area / union_area


def find_grid_cell(
    box: dict,
    width: float,
    height: float,
    grid: int = GRID_SIZE,
    overlap: float = CELL_OVERLAP
) -> int:
    """
    Find which grid cell a bounding box center falls into.
    Input/Pre-Condition: Bounding box and image dimensions
    Output/Post-Condition: Returns grid cell index (0 to grid*grid-1)
    """
    rects = cell_rects(width, height, grid, overlap)
    cx, cy = box_center(box)

    for i, rect in enumerate(rects):
        x1, y1, x2, y2 = rect
        if x1 <= cx < x2 and y1 <= cy < y2:
            return i

    # If no cell contains the center, return the cell with closest center
    best_cell = 0
    best_distance = float('inf')

    for i, rect in enumerate(rects):
        x1, y1, x2, y2 = rect
        rect_center_x = (x1 + x2) / 2
        rect_center_y = (y1 + y2) / 2
        distance = (cx - rect_center_x) ** 2 + (cy - rect_center_y) ** 2

        if distance < best_distance:
            best_distance = distance
            best_cell = i

    return best_cell


def process_correction(
    original_detection: dict,
    corrected_detection: dict,
    image_width: float,
    image_height: float,
    search_method: str = "q_learning_b"
) -> dict:
    """
    Process a user correction and generate feedback record.
    Input/Pre-Condition: Original and corrected detections with image dimensions
    Output/Post-Condition: Returns processed feedback record with grid cell and IoU
    """
    # Find grid cell for corrected detection
    grid_cell = find_grid_cell(corrected_detection, image_width, image_height)

    # Calculate IoU between original and corrected
    iou = calculate_iou(original_detection, corrected_detection)

    # Determine correction quality
    if iou >= 0.5:
        quality = "high"
    elif iou >= 0.25:
        quality = "medium"
    else:
        quality = "low"

    # Generate feedback record
    feedback = {
        "original_detection": original_detection,
        "corrected_detection": corrected_detection,
        "grid_cell": grid_cell,
        "iou": iou,
        "quality": quality,
        "search_method": search_method,
        "image_width": image_width,
        "image_height": image_height
    }

    return feedback


def get_grid_cell_label(cell: int) -> str:
    """
    Get a human-readable label for a grid cell.
    Input/Pre-Condition: Grid cell index (0-15 for 4x4 grid)
    Output/Post-Condition: Returns label like "Row 1, Cell 2"
    """
    row = cell // GRID_SIZE
    col = cell % GRID_SIZE
    return f"Row {row + 1}, Cell {col + 1}"


def get_cell_coordinates(cell: int) -> Tuple[int, int]:
    """
    Get row and column for a grid cell.
    Input/Pre-Condition: Grid cell index
    Output/Post-Condition: Returns (row, col) tuple
    """
    return divmod(cell, GRID_SIZE)