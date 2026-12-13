"""
Single-Image Morphing Attack Detection (MAD) Routes.
Implements the Application Layer (Backend API) of the MorphDetect 3-tier architecture:
  - GET/POST /             : Web UI upload, face alignment, MAD inference, Grad-CAM, audit logging
  - POST /api/analyze      : Paper-aligned REST endpoint (UML Sequence Diagram, Figure 1)
  - POST /api/mad/analyze  : Legacy REST alias preserved for backwards compatibility
  - GET  /api/model-info   : Active Intelligence Layer model metadata & configuration
"""

import io
import logging
import time
from typing import Any, Dict, Optional, Tuple

from flask import Blueprint, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from database.db import record_prediction
from services.mad_service import MADService, allowed_file, validate_image_bytes

logger = logging.getLogger(__name__)

mad_bp = Blueprint("mad", __name__)


def render_result(
    *,
    result: Optional[dict] = None,
    message: Optional[str] = None,
    message_type: Optional[str] = None,
) -> str:
    """Render index.html with standard template variables."""
    mad_service = MADService.get_instance()
    return render_template(
        "index.html",
        result=result,
        message=message,
        message_type=message_type,
        current_page="mad",
        model_ready=mad_service.is_ready,
        checkpoint_info=mad_service.checkpoint_info,
        face_alignment_enabled=config.ENABLE_FACE_ALIGNMENT,
    )


def _parse_bool_arg(value: Optional[str], default: Optional[bool]) -> Optional[bool]:
    if value is None or value == "":
        return default
    lowered = value.strip().lower()
    if lowered in ("true", "1", "yes", "on"):
        return True
    if lowered in ("false", "0", "no", "off"):
        return False
    return default


def _run_api_analysis() -> Tuple[Any, int]:
    """Shared handler for POST /api/analyze and POST /api/mad/analyze."""
    mad_service = MADService.get_instance()
    file = request.files.get("image") or request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"status": "Error", "error": "No image file provided"}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "status": "Error",
            "error": "Unsupported file format. Please upload JPG, JPEG, PNG, or WEBP.",
        }), 400

    raw_bytes = file.read()
    if not raw_bytes:
        return jsonify({"status": "Error", "error": "Uploaded file is empty."}), 400

    err = validate_image_bytes(raw_bytes)
    if err:
        return jsonify({"status": "Error", "error": err}), 400

    try:
        image = Image.open(io.BytesIO(raw_bytes))
        image = ImageOps.exif_transpose(image) or image
        image = image.convert("RGB")
    except Exception as exc:
        return jsonify({"status": "Error", "error": f"Failed to decode image: {str(exc)}"}), 400

    if not mad_service.is_ready:
        return jsonify({"status": "Error", "error": "Model weights unavailable"}), 503

    align_face = _parse_bool_arg(
        request.form.get("align_face") or request.args.get("align_face"),
        default=None,
    )
    compute_gradcam = bool(
        _parse_bool_arg(
            request.form.get("gradcam") or request.args.get("gradcam"),
            default=True,
        )
    )
    threshold_raw = request.form.get("threshold") or request.args.get("threshold")
    threshold: Optional[float] = None
    if threshold_raw is not None and threshold_raw != "":
        try:
            threshold = float(threshold_raw)
        except ValueError:
            return jsonify({"status": "Error", "error": "Invalid threshold parameter"}), 400
        if not (0.0 <= threshold <= 100.0):
            return jsonify({"status": "Error", "error": "Threshold must be between 0.0 and 100.0"}), 400

    start_time = time.perf_counter()
    try:
        result = mad_service.classify_image(
            image,
            threshold=threshold,
            compute_gradcam=compute_gradcam,
            align_face=align_face,
        )
    except Exception as exc:
        logger.error("API MAD inference failed: %s", exc, exc_info=True)
        return jsonify({"status": "Error", "error": "Inference failed during image analysis."}), 500
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    result["processing_time_ms"] = round(elapsed_ms, 1)
    result["model_info"] = dict(mad_service.checkpoint_info)

    record_prediction(
        module_type="single_mad",
        verdict=result["verdict"],
        confidence=result["confidence"],
        bonafide_prob=result["bonafide_prob"],
        morphed_prob=result["morphed_prob"],
        filename=file.filename,
        threshold_used=result["threshold_used"],
        processing_time_ms=elapsed_ms,
        metadata={
            "dimensions": f"{image.width}x{image.height}",
            "checkpoint": result["checkpoint"],
            "architecture": result["architecture"],
            "alignment_method": result.get("face_alignment", {}).get("alignment_method"),
            "anomaly_score": result["anomaly_score"],
        },
    )

    return jsonify(result), 200


@mad_bp.route("/", methods=["GET", "POST"])
def index():
    """Single-image upload and morphing attack detection."""
    mad_service = MADService.get_instance()

    if request.method != "POST":
        return render_result()

    file = request.files.get("image")

    # 1. Presence check
    if file is None or not file.filename:
        return render_result(message="Please select an image.", message_type="error")

    original_filename: str = file.filename

    # 2. Extension check
    if not allowed_file(original_filename):
        return render_result(
            message="Unsupported file type. Please upload JPG, JPEG, PNG, or WEBP.",
            message_type="error",
        )

    # 3. Read raw bytes
    raw_bytes = file.read()
    if not raw_bytes:
        return render_result(
            message="The uploaded file is empty.",
            message_type="error",
        )

    # 4. Structural validation
    validation_error = validate_image_bytes(raw_bytes)
    if validation_error:
        return render_result(message=validation_error, message_type="error")

    # 5. Open image, handle EXIF, RGB conversion
    try:
        image = Image.open(io.BytesIO(raw_bytes))
    except (UnidentifiedImageError, OSError):
        return render_result(
            message="The uploaded file is not a valid image.",
            message_type="error",
        )

    try:
        image = ImageOps.exif_transpose(image) or image
    except Exception as exc:
        logger.warning("EXIF transpose skipped: %s", exc)

    image = image.convert("RGB")

    # 6. Model availability guard
    if not mad_service.is_ready:
        return render_result(
            message="Model weights not found. System cannot perform classification.",
            message_type="error",
        )

    # Optional form override for face alignment
    align_face = _parse_bool_arg(request.form.get("align_face"), default=None)

    # 7. Classification, Face Alignment, and Grad-CAM
    start_time = time.perf_counter()
    try:
        result = mad_service.classify_image(image, align_face=align_face)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        result["processing_time_ms"] = round(elapsed_ms, 1)

        # 8. Record audit log in SQLite
        record_prediction(
            module_type="single_mad",
            verdict=result["verdict"],
            confidence=result["confidence"],
            bonafide_prob=result["bonafide_prob"],
            morphed_prob=result["morphed_prob"],
            filename=original_filename,
            threshold_used=result["threshold_used"],
            processing_time_ms=elapsed_ms,
            metadata={
                "dimensions": f"{image.width}x{image.height}",
                "checkpoint": result["checkpoint"],
                "architecture": result["architecture"],
                "alignment_method": result.get("face_alignment", {}).get("alignment_method"),
                "anomaly_score": result["anomaly_score"],
            },
        )
    except Exception as exc:
        logger.error("Inference failed: %s", exc, exc_info=True)
        return render_result(
            message="An error occurred during image analysis. Please try again.",
            message_type="error",
        )

    return render_result(result=result)


@mad_bp.route("/api/analyze", methods=["POST"])
def api_analyze_morphdetect():
    """Paper-aligned REST endpoint: POST /api/analyze (MorphDetect Figure 1)."""
    return _run_api_analysis()


@mad_bp.route("/api/mad/analyze", methods=["POST"])
def api_analyze():
    """Legacy REST endpoint alias for single-image classification."""
    return _run_api_analysis()


@mad_bp.route("/api/model-info", methods=["GET"])
def api_model_info():
    """Return active MAD Intelligence Layer architecture and preprocessing configuration."""
    mad_service = MADService.get_instance()
    payload: Dict[str, Any] = {
        "model_ready": mad_service.is_ready,
        "checkpoint_info": mad_service.checkpoint_info,
        "face_alignment_enabled": config.ENABLE_FACE_ALIGNMENT,
        "decision_threshold": mad_service.default_threshold,
        "supported_architectures": ["EfficientNet-B7", "ResNet-50"],
        "device": str(mad_service.device),
    }
    return jsonify(payload), 200
