"""
Face Detection, Eye-Coordinate Alignment, and Quality Assessment Service.
Implements Modules 1 & 2 of the MorphDetect architecture:
  1. Automatic Face Detection (regardless of background) using OpenCV Haar Cascades.
  2. Cropping & Eye-Coordinate Alignment (similarity transform normalizing eye roll & scale).
  3. Quality Metrics (Laplacian sharpness, illumination brightness, bounding boxes).
"""

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import cv2.data
import numpy as np
from PIL import Image

import config

logger = logging.getLogger(__name__)


class FaceDetector:
    """Detects faces, localizes eyes for coordinate normalization, and evaluates quality."""

    _instance: Optional["FaceDetector"] = None

    def __init__(self):
        # Load frontal face cascades from OpenCV data directory
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade_alt_path = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
        eye_path = cv2.data.haarcascades + "haarcascade_eye.xml"
        eye_glasses_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"

        self.classifier = cv2.CascadeClassifier(cascade_path)
        self.alt_classifier = cv2.CascadeClassifier(cascade_alt_path)
        self.eye_classifier = cv2.CascadeClassifier(eye_path)
        self.eye_glasses_classifier = cv2.CascadeClassifier(eye_glasses_path)

        if self.classifier.empty():
            logger.warning("Primary Haar Cascade could not be loaded from %s", cascade_path)
        if self.eye_classifier.empty():
            logger.warning("Eye Haar Cascade could not be loaded from %s", eye_path)

    @classmethod
    def get_instance(cls) -> "FaceDetector":
        """Get or initialize singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def detect_faces(
        self,
        image: Image.Image,
        min_size: Tuple[int, int] = (60, 60),
    ) -> List[Tuple[int, int, int, int]]:
        """Detect face bounding boxes in a PIL Image.

        Returns list of (x, y, width, height) boxes in original image coordinates.
        """
        np_img = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)

        # Adapt min_size for smaller images so closely framed portraits still detect cleanly
        h_img, w_img = gray.shape[:2]
        eff_min = (
            min(min_size[0], max(24, w_img // 5)),
            min(min_size[1], max(24, h_img // 5)),
        )

        # Primary detector
        faces = self.classifier.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=eff_min,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        # Fallback to alternative classifier if primary finds none
        if len(faces) == 0 and not self.alt_classifier.empty():
            faces = self.alt_classifier.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=eff_min,
            )

        # Border-padded fallback for tightly cropped portraits (e.g., SSMD 256x256)
        if len(faces) == 0:
            pad_x = max(16, int(w_img * 0.15))
            pad_y = max(16, int(h_img * 0.15))
            padded = cv2.copyMakeBorder(
                gray, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE
            )
            padded_faces = self.alt_classifier.detectMultiScale(
                padded,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=eff_min,
            )
            if len(padded_faces) > 0:
                remapped: List[Tuple[int, int, int, int]] = []
                for (px, py, pw, ph) in padded_faces:
                    rx = max(0, int(px) - pad_x)
                    ry = max(0, int(py) - pad_y)
                    rw = min(w_img - rx, int(pw))
                    rh = min(h_img - ry, int(ph))
                    if rw > 0 and rh > 0:
                        remapped.append((rx, ry, rw, rh))
                return remapped

        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    def detect_eyes(
        self,
        image: Image.Image,
        face_bbox: Tuple[int, int, int, int],
    ) -> Optional[Dict[str, Any]]:
        """Locate left and right eye centers within a detected face bounding box.

        Uses geometric validation (upper face half, left/right partitioning,
        plausible inter-ocular distance, and roll angle <= 35 degrees) to reject
        spurious detections such as nostrils or glasses rims.

        Returns dict with left_eye, right_eye (in full-image coordinates),
        angle_deg, and inter_ocular_dist, or None if a valid pair is not found.
        """
        if self.eye_classifier.empty() and self.eye_glasses_classifier.empty():
            return None

        np_img = np.array(image.convert("RGB"))
        h_img, w_img = np_img.shape[:2]
        fx, fy, fw, fh = face_bbox

        x1 = max(0, fx)
        y1 = max(0, fy)
        x2 = min(w_img, fx + fw)
        y2 = min(h_img, fy + int(fh * 0.62))  # Eyes reside in the upper ~60% of the face
        if x2 - x1 < 24 or y2 - y1 < 16:
            return None

        roi_gray = cv2.cvtColor(np_img[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
        roi_gray = cv2.equalizeHist(roi_gray)

        roi_w = x2 - x1
        roi_h = y2 - y1
        min_eye = (max(10, int(roi_w * 0.10)), max(8, int(roi_h * 0.12)))
        max_eye = (int(roi_w * 0.45), int(roi_h * 0.65))

        candidates: List[Tuple[int, int, int, int]] = []
        if not self.eye_classifier.empty():
            detected = self.eye_classifier.detectMultiScale(
                roi_gray,
                scaleFactor=1.08,
                minNeighbors=4,
                minSize=min_eye,
                maxSize=max_eye,
            )
            candidates.extend((int(ex), int(ey), int(ew), int(eh)) for (ex, ey, ew, eh) in detected)

        if len(candidates) < 2 and not self.eye_glasses_classifier.empty():
            detected_g = self.eye_glasses_classifier.detectMultiScale(
                roi_gray,
                scaleFactor=1.08,
                minNeighbors=3,
                minSize=min_eye,
                maxSize=max_eye,
            )
            candidates.extend((int(ex), int(ey), int(ew), int(eh)) for (ex, ey, ew, eh) in detected_g)

        if len(candidates) < 2:
            return None

        # Partition into left-side and right-side eye candidates (in viewer coordinates)
        left_cands: List[Tuple[float, float, float]] = []
        right_cands: List[Tuple[float, float, float]] = []
        for (ex, ey, ew, eh) in candidates:
            cx = ex + ew * 0.5
            cy = ey + eh * 0.5
            # Reject extreme outer margins or too close to bottom of upper ROI
            if cy < roi_h * 0.12 or cy > roi_h * 0.90:
                continue
            area = float(ew * eh)
            if cx < roi_w * 0.50:
                left_cands.append((cx, cy, area))
            else:
                right_cands.append((cx, cy, area))

        if not left_cands or not right_cands:
            return None

        # Score every (left, right) candidate pair by geometric plausibility
        best_pair: Optional[Tuple[Tuple[float, float], Tuple[float, float], float, float]] = None
        best_cost = float("inf")
        for (lx, ly, _la) in left_cands:
            for (rx, ry, _ra) in right_cands:
                dx = rx - lx
                dy = ry - ly
                dist = math.hypot(dx, dy)
                if dx < roi_w * 0.20 or dx > roi_w * 0.78:
                    continue
                angle_deg = math.degrees(math.atan2(dy, dx))
                if abs(angle_deg) > 35.0:
                    continue
                # Ideal canonical eye positions inside face bbox: left ~(0.30, 0.50), right ~(0.70, 0.50) of upper ROI
                pos_err = (
                    abs((lx / roi_w) - 0.30)
                    + abs((rx / roi_w) - 0.70)
                    + abs((ly - ry) / max(roi_h, 1)) * 1.5
                )
                if pos_err < best_cost:
                    best_cost = pos_err
                    best_pair = ((x1 + lx, y1 + ly), (x1 + rx, y1 + ry), angle_deg, dist)

        if best_pair is None:
            return None

        left_pt, right_pt, angle_deg, dist = best_pair
        return {
            "left_eye": [round(left_pt[0], 2), round(left_pt[1], 2)],
            "right_eye": [round(right_pt[0], 2), round(right_pt[1], 2)],
            "angle_deg": round(angle_deg, 2),
            "inter_ocular_dist": round(dist, 2),
        }

    def align_face(
        self,
        image: Image.Image,
        output_size: int = 256,
        desired_left_eye: Tuple[float, float] = config.FACE_ALIGN_DESIRED_LEFT_EYE,
        padding_pct: float = 0.15,
        force_warp: bool = False,
    ) -> Tuple[Optional[Image.Image], Dict[str, Any]]:
        """Detect primary face, localize eyes, and perform eye-coordinate alignment.

        Implements MorphDetect Modules 1 & 2:
          - Face Detection
          - Cropping & Eye-Coordinates Normalization (affine similarity transform)

        To preserve forensic micro-texture cues (critical for MAD), if the input
        image is already a tightly framed, centered, upright facial portrait
        (face fills >= 40% of frame area, near-square aspect ratio, |roll| <= 4.5 deg)
        and `force_warp` is False, the original pixels are preserved without
        unnecessary affine resampling.

        Falls back gracefully to a padded bounding-box crop if eyes cannot be
        localized, or returns (None, report) if no face is detected.
        """
        rgb_img = image.convert("RGB")
        w_img, h_img = rgb_img.size
        faces = self.detect_faces(rgb_img)
        face_count = len(faces)

        if face_count == 0:
            quality = self.assess_quality(rgb_img)
            return None, {
                "face_detected": False,
                "face_count": 0,
                "aligned": False,
                "alignment_method": "none",
                "status": "no_face_detected",
                "message": "No face detected in the image.",
                "quality": quality,
                "bbox": None,
                "eye_coords": None,
                "roll_angle_deg": None,
            }

        primary_bbox = max(faces, key=lambda b: b[2] * b[3])
        x, y, w, h = primary_bbox
        quality = self.assess_quality(rgb_img, primary_bbox)
        eye_info = self.detect_eyes(rgb_img, primary_bbox)

        face_area_ratio = (w * h) / float(max(w_img * h_img, 1))
        aspect_ratio = w_img / float(max(h_img, 1))
        is_already_framed_portrait = (
            face_count == 1
            and face_area_ratio >= 0.38
            and 0.80 <= aspect_ratio <= 1.25
        )

        if eye_info is not None:
            lx, ly = eye_info["left_eye"]
            rx, ry = eye_info["right_eye"]
            dx = rx - lx
            dy = ry - ly
            dist = math.hypot(dx, dy)
            angle_deg = math.degrees(math.atan2(dy, dx))

            # Preserve lossless forensic micro-textures when already upright & tightly portrait-framed
            if not force_warp and is_already_framed_portrait and abs(angle_deg) <= 4.5:
                return rgb_img, {
                    "face_detected": True,
                    "face_count": face_count,
                    "aligned": True,
                    "alignment_method": "already_aligned_portrait",
                    "status": "aligned",
                    "message": (
                        f"Face detected and verified as already upright portrait "
                        f"(roll={angle_deg:+.1f}°); lossless pixels preserved for forensic analysis."
                    ),
                    "quality": quality,
                    "bbox": {"x": x, "y": y, "w": w, "h": h},
                    "eye_coords": {
                        "left_eye": eye_info["left_eye"],
                        "right_eye": eye_info["right_eye"],
                        "inter_ocular_dist": eye_info["inter_ocular_dist"],
                    },
                    "roll_angle_deg": eye_info["angle_deg"],
                    "output_size": output_size,
                }

            desired_right_eye_x = 1.0 - desired_left_eye[0]
            desired_dist = (desired_right_eye_x - desired_left_eye[0]) * output_size
            scale = desired_dist / max(dist, 1e-6)

            eyes_center = ((lx + rx) * 0.5, (ly + ry) * 0.5)
            rot_mat = cv2.getRotationMatrix2D(eyes_center, angle_deg, scale)
            rot_mat[0, 2] += (output_size * 0.5) - eyes_center[0]
            rot_mat[1, 2] += (output_size * desired_left_eye[1]) - eyes_center[1]

            np_rgb = np.array(rgb_img)
            aligned_np = cv2.warpAffine(
                np_rgb,
                rot_mat,
                (output_size, output_size),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            aligned_img = Image.fromarray(aligned_np)

            status = "aligned" if face_count == 1 else "aligned_multiple_faces"
            return aligned_img, {
                "face_detected": True,
                "face_count": face_count,
                "aligned": True,
                "alignment_method": "eye_coordinates",
                "status": status,
                "message": (
                    f"Face detected and eye-coordinate aligned (roll={angle_deg:+.1f}°)."
                    if face_count == 1
                    else f"{face_count} faces detected; largest face eye-coordinate aligned (roll={angle_deg:+.1f}°)."
                ),
                "quality": quality,
                "bbox": {"x": x, "y": y, "w": w, "h": h},
                "eye_coords": {
                    "left_eye": eye_info["left_eye"],
                    "right_eye": eye_info["right_eye"],
                    "inter_ocular_dist": eye_info["inter_ocular_dist"],
                },
                "roll_angle_deg": eye_info["angle_deg"],
                "output_size": output_size,
            }

        # If already a tightly framed single portrait and eyes were not localized, avoid cropping artifacts
        if not force_warp and is_already_framed_portrait:
            return rgb_img, {
                "face_detected": True,
                "face_count": face_count,
                "aligned": False,
                "alignment_method": "already_framed_portrait",
                "status": "portrait_preserved",
                "message": "Tightly framed portrait detected; original pixels preserved for forensic analysis.",
                "quality": quality,
                "bbox": {"x": x, "y": y, "w": w, "h": h},
                "eye_coords": None,
                "roll_angle_deg": None,
            }

        # Fallback: padded bounding-box face crop (for uncropped photos with background)
        pad_x = int(w * padding_pct)
        pad_y = int(h * padding_pct)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w_img, x + w + pad_x)
        y2 = min(h_img, y + h + pad_y)
        face_crop = rgb_img.crop((x1, y1, x2, y2))

        status = "bbox_cropped" if face_count == 1 else "bbox_cropped_multiple_faces"
        return face_crop, {
            "face_detected": True,
            "face_count": face_count,
            "aligned": False,
            "alignment_method": "bbox_crop",
            "status": status,
            "message": "Face detected and cropped (eye landmarks not localized; using padded face crop).",
            "quality": quality,
            "bbox": {"x": x, "y": y, "w": w, "h": h},
            "crop_coords": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "eye_coords": None,
            "roll_angle_deg": None,
        }

    def assess_quality(
        self,
        image: Image.Image,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, Any]:
        """Assess image sharpness and illumination.

        Args:
            image: PIL image or face crop.
            bbox: Optional bounding box to isolate face region.
        """
        np_img = np.array(image.convert("RGB"))
        if bbox is not None:
            x, y, w, h = bbox
            h_img, w_img = np_img.shape[:2]
            x, y = max(0, x), max(0, y)
            w, h = min(w, w_img - x), min(h, h_img - y)
            roi = np_img[y : y + h, x : x + w]
        else:
            roi = np_img

        if roi.size == 0:
            return {"sharpness": 0.0, "brightness": 0.0, "quality_passed": False, "reason": "Empty region"}

        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)

        # Sharpness score via Laplacian variance
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # Brightness / illumination via mean intensity
        brightness = float(np.mean(gray))

        # Quality criteria
        is_blurry = sharpness < 30.0
        is_underexposed = brightness < 40.0
        is_overexposed = brightness > 220.0

        quality_passed = not (is_blurry or is_underexposed or is_overexposed)

        warnings = []
        if is_blurry:
            warnings.append("Image may be blurry (low sharpness score)")
        if is_underexposed:
            warnings.append("Image is underexposed/too dark")
        if is_overexposed:
            warnings.append("Image is overexposed/too bright")

        return {
            "sharpness": round(sharpness, 1),
            "brightness": round(brightness, 1),
            "quality_passed": quality_passed,
            "warnings": warnings,
        }

    def extract_face(
        self,
        image: Image.Image,
        padding_pct: float = 0.15,
        align: bool = False,
        output_size: int = 256,
    ) -> Tuple[Optional[Image.Image], Dict[str, Any]]:
        """Detect and crop (or optionally eye-align) the primary face from image.

        Preserves backwards-compatible return structure for live screening & matching.
        """
        if align:
            return self.align_face(image, output_size=output_size, padding_pct=padding_pct)

        w_img, h_img = image.size
        faces = self.detect_faces(image)

        face_count = len(faces)
        if face_count == 0:
            quality = self.assess_quality(image)
            return None, {
                "face_count": 0,
                "status": "no_face_detected",
                "message": "No face detected in the image. Please position face clearly in good lighting.",
                "quality": quality,
                "bbox": None,
            }

        # Select largest face by area if multiple detected
        primary_bbox = max(faces, key=lambda b: b[2] * b[3])
        x, y, w, h = primary_bbox

        # Add margin / padding
        pad_x = int(w * padding_pct)
        pad_y = int(h * padding_pct)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w_img, x + w + pad_x)
        y2 = min(h_img, y + h + pad_y)

        face_crop = image.crop((x1, y1, x2, y2))
        quality = self.assess_quality(image, primary_bbox)

        status = "success" if face_count == 1 else "multiple_faces_detected"
        message = (
            "Single primary face detected and aligned."
            if face_count == 1
            else f"Warning: {face_count} faces detected. Using the largest face."
        )

        return face_crop, {
            "face_count": face_count,
            "status": status,
            "message": message,
            "quality": quality,
            "bbox": {"x": x, "y": y, "w": w, "h": h},
            "crop_coords": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        }
