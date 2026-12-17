from app.detector import detect_waldo
from app.rl_detector import detect_waldo_rl

SEARCH_METHODS = ("q_learning_b", "yolo")


def get_grid_cell_from_detection(detection: dict, width: float, height: float, grid_size: int = 4, cell_overlap: float = 0.25) -> int:
    """
    Calculate which grid cell a detection falls into.
    Input/Pre-Condition: Detection box and image dimensions
    Output/Post-Condition: Returns grid cell index (0 to grid_size*grid_size-1)
    """
    from app.feedback_processor import find_grid_cell
    return find_grid_cell(detection, width, height, grid_size, cell_overlap)


def build_search_response(detections: list, mock: bool = True, regions_examined: int = None, image_width: float = None, image_height: float = None) -> dict:
    """ 
    Creates a consistent response for image searches
    Input/Pre-Condition: Takes a list of detection dictionaries and a bool for if the detections are simulated or not
    Output/Post-Condition: Returns a dict with structured search results
    """
    found = len(detections) > 0

    if mock:
        message = ("Simulated detection, no AI detection" if found else "Simulated non-detection, no AI detection")
    else:
        message = ("Waldo may have been found." if found else "No Waldo detected.")

    # Add grid cell information for each detection if image dimensions provided
    detections_with_cells = []
    for det in detections:
        det_with_cell = det.copy()
        if image_width and image_height:
            det_with_cell["grid_cell"] = get_grid_cell_from_detection(det, image_width, image_height)
            det_with_cell["grid_label"] = get_grid_label(det_with_cell["grid_cell"])
        detections_with_cells.append(det_with_cell)

    return {
        "success": True,
        "mock": mock,
        "found": found,
        "message": message,
        "detections": detections_with_cells,
        "regions_examined": regions_examined
    }


def get_grid_label(cell: int) -> str:
    """
    Get human-readable grid cell label.
    Input/Pre-Condition: Grid cell index
    Output/Post-Condition: Returns label like "Row 1, Cell 1"
    """
    from app.feedback_processor import get_grid_cell_label
    return get_grid_cell_label(cell)


def search_image(image, method: str = "q_learning_b") -> dict:
    """ 
    Coordinates an image search request using selected detection method
    Input/Pre-Condition: Accepts an image (Flask FileStorage or io.BytesIO), and search method
    Output/Post-Condition: Returns detections, grid cells examined, and YOLO inference info
    """
    if method not in SEARCH_METHODS:
        raise ValueError(f"Unsupported search method: {method}")

    # Handle both Flask FileStorage and io.BytesIO objects for test compatibility
    # - Flask FileStorage (API uploads): has .stream attribute containing the actual stream
    # - io.BytesIO (test mocks): IS the stream object itself
    # This abstraction allows the same code to work for both production and test use cases
    if hasattr(image, 'stream'):
        # Flask FileStorage object
        image_stream = image.stream
    else:
        # io.BytesIO object or similar
        image_stream = image

    # Get image dimensions for grid cell calculation
    image_stream.seek(0, 2)
    file_size = image_stream.tell()
    image_stream.seek(0)

    from PIL import Image
    from io import BytesIO

    image_stream.seek(0)
    pil_image = Image.open(image_stream)
    width, height = pil_image.size
    image_stream.seek(0)  # Reset for processing

    if method == "q_learning_b":
        result = detect_waldo_rl(image)
    else:
        result = detect_waldo(image)

    response = build_search_response(
        result["detections"],
        mock=False,
        regions_examined=result["regions_examined"],
        image_width=width,
        image_height=height
    )
    response["search_method"] = method
    response["image_dimensions"] = {"width": width, "height": height}

    if "yolo_tiles_processed" in result:
        response["yolo_tiles_processed"] = result["yolo_tiles_processed"]

    return response
