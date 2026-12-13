"""
Live Webcam Screening Routes.
Provides frontend UI and streaming REST endpoint for real-time face detection and MAD inference.
"""

import logging
from flask import Blueprint, jsonify, render_template, request

import config
from database.db import record_prediction
from services.live_screening import LiveScreeningService
from services.mad_service import MADService

logger = logging.getLogger(__name__)

live_bp = Blueprint("live", __name__)


@live_bp.route("/live")
def live_page():
    """Render live webcam screening interface."""
    mad = MADService.get_instance()
    return render_template(
        "live_screening.html",
        current_page="live",
        model_ready=mad.is_ready,
        threshold=mad.default_threshold,
    )


@live_bp.route("/api/live/screen", methods=["POST"])
def screen_frame():
    """Analyze a single video frame sent from the client webcam.

    Expected JSON body:
        { "frame": "data:image/jpeg;base64,...", "threshold": 50.0 }
    """
    data = request.get_json(silent=True)
    if not data or "frame" not in data:
        return jsonify({"success": False, "error": "Missing frame payload"}), 400

    frame_base64 = data["frame"]
    if not isinstance(frame_base64, str) or not frame_base64.strip():
        return jsonify({"success": False, "error": "Frame payload must be a non-empty base64 string"}), 400

    raw_threshold = data.get("threshold", None)
    threshold = None
    if raw_threshold is not None and raw_threshold != "":
        try:
            threshold = float(raw_threshold)
        except (TypeError, ValueError):
            return jsonify({"success": False, "error": "Threshold must be a number between 0 and 100"}), 400
        if not (0.0 <= threshold <= 100.0):
            return jsonify({"success": False, "error": "Threshold must be between 0.0 and 100.0"}), 400

    screening_service = LiveScreeningService.get_instance()
    result = screening_service.process_frame(frame_base64, threshold=threshold)

    # If a face was evaluated and flagged or high confidence, optionally audit log to DB
    if result.get("success") and result.get("face_detected"):
        # Log to database (privacy: no image bytes are stored)
        record_prediction(
            module_type="live_screening",
            verdict=result.get("verdict", "Unknown"),
            confidence=result.get("confidence"),
            bonafide_prob=result.get("bonafide_prob"),
            morphed_prob=result.get("morphed_prob"),
            filename="live_webcam_frame",
            threshold_used=result.get("threshold_used"),
            face_detected=1,
            processing_time_ms=result.get("processing_time_ms"),
            metadata={
                "quality": result.get("quality"),
                "status": result.get("status"),
            },
        )

    return jsonify(result)
