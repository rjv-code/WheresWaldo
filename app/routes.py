from flask import Blueprint, render_template, request, jsonify, current_app
from app.validation import validate_image
from app.search_controller import search_image

main = Blueprint("main", __name__)


def validation_error_response(error):
    # convert validation error into JSON response
    error_code, message = error

    status_code = 413 if error_code == "IMAGE_TOO_LARGE" else 400

    return jsonify({"success": False, "error": error_code, "message": message}), status_code


@main.route("/")
def home():
    return render_template("index.html")


@main.route("/api/upload", methods=["POST"])
def upload_image():
    image = request.files.get("image")

    # perform validation on image
    error = validate_image(image)

    if error:
        return validation_error_response(error)

    return jsonify({"success": True, "message": "Image received successfully"})


@main.route("/api/search", methods=["POST"])
def search():
    image = request.files.get("image")

    # perform validation on image
    error = validate_image(image)
    
    if error:
        return validation_error_response(error)

    method = request.form.get("method", "q_learning_b")

    if method not in ("q_learning_b", "yolo"):
        return jsonify({
            "success": False,
            "error": "INVALID_SEARCH_METHOD",
            "message": "Invalid search method selected."
        }), 400

    try:
        # pass validated image to search controller
        result = search_image(image, method=method)

        # return result as JSON
        return jsonify(result), 200
    except Exception:
        # record exception in Flask server logs
        current_app.logger.exception("Image search failed unexpectedly")

        # return safe error response to client
        return jsonify({
            "success": False,
            "error": "SEARCH_FAILED",
            "message": "An unexpected error occurred while processing the image."
        }), 500


@main.route("/api/feedback", methods=["POST"])
def submit_feedback():
    """
    Submit user correction for a Waldo detection.
    Input/Pre-Condition: Valid JSON with image_id, original_detection, corrected_detection, grid_cell
    Output/Post-Condition: Returns success status and stored correction ID
    """
    try:
        data = request.get_json()

        # Validate required fields
        required_fields = ["image_id", "original_detection", "corrected_detection", "grid_cell"]
        for field in required_fields:
            if field not in data:
                return jsonify({
                    "success": False,
                    "error": "MISSING_FIELD",
                    "message": f"Missing required field: {field}"
                }), 400

        # Extract data
        image_id = data["image_id"]
        original_detection = data["original_detection"]
        corrected_detection = data["corrected_detection"]
        grid_cell = data["grid_cell"]
        search_method = data.get("search_method", "q_learning_b")
        user_id = data.get("user_id", "anonymous")

        # Validate grid cell range (0-15 for 4x4 grid)
        if not isinstance(grid_cell, int) or grid_cell < 0 or grid_cell > 15:
            return jsonify({
                "success": False,
                "error": "INVALID_GRID_CELL",
                "message": "Grid cell must be an integer between 0 and 15"
            }), 400

        # Store the correction using the feedback module
        from evaluation.feedback import store_correction

        correction = store_correction(
            image_id=image_id,
            original_detection=original_detection,
            corrected_detection=corrected_detection,
            grid_cell=grid_cell,
            search_method=search_method,
            user_id=user_id
        )

        return jsonify({
            "success": True,
            "message": "Correction received and stored",
            "correction_id": correction["id"]
        }), 200

    except Exception as e:
        current_app.logger.exception("Feedback submission failed")
        return jsonify({
            "success": False,
            "error": "FEEDBACK_ERROR",
            "message": f"Failed to store feedback: {str(e)}"
        }), 500


@main.route("/api/feedback/stats", methods=["GET"])
def get_feedback_stats():
    """
    Get statistics about stored corrections.
    Output/Post-Condition: Returns summary statistics of all corrections
    """
    try:
        from evaluation.feedback import get_correction_statistics

        stats = get_correction_statistics()

        return jsonify({
            "success": True,
            "statistics": stats
        }), 200

    except Exception as e:
        current_app.logger.exception("Failed to get feedback statistics")
        return jsonify({
            "success": False,
            "error": "STATS_ERROR",
            "message": f"Failed to get statistics: {str(e)}"
        }), 500
