"""
Live Webcam Screening Service.
Processes incoming video frames: validates payload, detects faces, crops primary face region,
and evaluates Morphing Attack Detection (MAD) probabilities.
Biometric Privacy: Never persists webcam frames to disk.
"""

import base64
import io
import logging
import time
from typing import Any, Dict, Optional

from PIL import Image

from services.face_detection import FaceDetector
from services.mad_service import MADService

logger = logging.getLogger(__name__)


class LiveScreeningService:
    """Orchestrates live frame ingestion, face detection, and MAD screening."""

    _instance: Optional["LiveScreeningService"] = None

    def __init__(self):
        self.detector = FaceDetector.get_instance()
        self.mad = MADService.get_instance()

    @classmethod
    def get_instance(cls) -> "LiveScreeningService":
        """Get or initialize singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def process_frame(
        self,
        base64_frame: str,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Process a single base64-encoded webcam frame.

        Args:
            base64_frame: Data URI or raw base64 JPEG string from the browser.
            threshold: Morphed probability threshold.
        """
        start_time = time.perf_counter()

        # 1. Validate & clean base64 header
        if not isinstance(base64_frame, str) or not base64_frame.strip():
            return {
                "success": False,
                "status": "error",
                "message": "Malformed video frame data received.",
                "processing_time_ms": 0.0,
            }
        if "," in base64_frame:
            base64_frame = base64_frame.split(",", 1)[1]

        try:
            image_data = base64.b64decode(base64_frame)
            frame_img = Image.open(io.BytesIO(image_data)).convert("RGB")
        except Exception as exc:
            logger.warning("Failed to decode base64 webcam frame: %s", exc)
            return {
                "success": False,
                "status": "error",
                "message": "Malformed video frame data received.",
                "processing_time_ms": 0.0,
            }

        # 2. Face detection & cropping
        face_crop, det_report = self.detector.extract_face(frame_img)

        # Handle face detection scenarios
        if det_report["face_count"] == 0 or face_crop is None:
            elapsed = (time.perf_counter() - start_time) * 1000.0
            return {
                "success": True,
                "status": "no_face",
                "message": "No face detected. Please face the camera directly.",
                "face_detected": False,
                "face_count": 0,
                "bbox": None,
                "quality": det_report.get("quality"),
                "processing_time_ms": round(elapsed, 1),
            }

        # 3. Model classification on face crop
        try:
            # We skip Grad-CAM and redundant face alignment for live screening to maximize frame throughput
            mad_result = self.mad.classify_image(
                face_crop,
                threshold=threshold,
                compute_gradcam=False,
                align_face=False,
            )
        except Exception as exc:
            logger.error("MAD inference on webcam frame failed: %s", exc)
            elapsed = (time.perf_counter() - start_time) * 1000.0
            return {
                "success": False,
                "status": "error",
                "message": "Inference error during frame screening.",
                "processing_time_ms": round(elapsed, 1),
            }

        elapsed = (time.perf_counter() - start_time) * 1000.0

        status = "ok" if det_report["face_count"] == 1 else "multiple_faces"
        message = (
            "Screening active"
            if det_report["face_count"] == 1
            else f"Warning: {det_report['face_count']} faces detected in frame."
        )

        return {
            "success": True,
            "status": status,
            "message": message,
            "face_detected": True,
            "face_count": det_report["face_count"],
            "bbox": det_report["bbox"],
            "quality": det_report.get("quality"),
            "label": mad_result["label"],
            "verdict": mad_result["verdict"],
            "confidence": round(mad_result["confidence"], 2),
            "bonafide_prob": round(mad_result["bonafide_prob"], 2),
            "morphed_prob": round(mad_result["morphed_prob"], 2),
            "threshold_used": mad_result["threshold_used"],
            "processing_time_ms": round(elapsed, 1),
        }
