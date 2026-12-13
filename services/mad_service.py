"""
Morphing Attack Detection (MAD) Service.
Implements the MorphDetect Intelligence Layer:
  - Automatic Face Detection & Eye-Coordinate Alignment (Modules 1 & 2)
  - Normalization to model native resolution (Module 3)
  - Multi-Backbone Feature Extraction & Classification supporting EfficientNet-B7
    (MorphDetect paper architecture) and ResNet-50 (baseline checkpoints) (Modules 4 & 5)
  - Softmax Probability Scoring, Raw Logits, & Anomaly Level (Module 6)
  - Architecture-agnostic Grad-CAM attention visualization
"""

import base64
import io
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, cast

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from werkzeug.utils import secure_filename

import config
from services.face_detection import FaceDetector
from services.model_architectures import (
    ARCH_DISPLAY_NAMES,
    ARCH_EFFICIENTNET_B7,
    ARCH_RESNET50,
    CANONICAL_CLASS_TO_INDEX,
    DEFAULT_INPUT_SIZES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_mad_model,
    detect_architecture_from_state_dict,
    get_gradcam_target_layer,
)

logger = logging.getLogger(__name__)


def allowed_file(filename: str) -> bool:
    """Return True if `filename` has an allowed image extension."""
    safe_name = secure_filename(filename)
    if not safe_name or "." not in safe_name:
        return False
    extension = safe_name.rsplit(".", 1)[1].lower()
    return extension in config.ALLOWED_EXTENSIONS


def validate_image_bytes(raw_bytes: bytes) -> Optional[str]:
    """Run structural checks on uploaded image bytes.

    Returns an error message string if validation fails, or None on success.
    """
    if len(raw_bytes) < config.MIN_IMAGE_BYTES:
        return "The uploaded file is too small to be a valid image."

    # PIL verify() detects truncated / corrupted images.
    try:
        check_img = Image.open(io.BytesIO(raw_bytes))
        check_img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        logger.warning("Image verification failed: %s", exc)
        return "The uploaded file appears to be corrupted or is not a valid image."

    # Re-open to read actual format and dimensions (verify() closes file).
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        width, height = img.size
    except Exception as exc:
        logger.warning("Image re-open failed after verify: %s", exc)
        return "The uploaded file could not be read as an image."

    # MIME / format validation
    pil_mime = Image.MIME.get(img.format or "", "")
    if pil_mime and pil_mime not in config.ALLOWED_MIME_TYPES:
        return (
            f"Detected image type '{pil_mime}' is not supported. "
            "Please upload JPG, JPEG, PNG, or WEBP."
        )

    # Minimum dimension check
    if width < config.MIN_IMAGE_DIMENSION or height < config.MIN_IMAGE_DIMENSION:
        return (
            f"Image is too small ({width}×{height}). "
            f"Minimum size is {config.MIN_IMAGE_DIMENSION}×{config.MIN_IMAGE_DIMENSION} pixels."
        )

    return None


def _encode_pil_jpeg_data_uri(img: Image.Image, quality: int = 85) -> str:
    """Encode a PIL Image as a base64 JPEG data URI."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def compute_anomaly_level(morphed_prob_pct: float) -> str:
    """Map morphed probability (0..100%) to a human-readable anomaly level."""
    if morphed_prob_pct >= 70.0:
        return "High"
    if morphed_prob_pct >= 35.0:
        return "Moderate"
    return "Low"


class MADService:
    """Singleton service for Morphing Attack Detection inference and explainability."""

    _instance: Optional["MADService"] = None

    def __init__(
        self,
        model_path: Optional[Path] = None,
        architecture: Optional[str] = None,
    ):
        self.device = torch.device(config.DEVICE)
        self.model_path = Path(model_path) if model_path is not None else config.MODEL_PATH
        self.forced_architecture = architecture or config.MAD_ARCHITECTURE
        self.architecture: str = ARCH_RESNET50
        self.model: Optional[nn.Module] = None
        self.input_size: int = 256
        self.norm_mean = list(IMAGENET_MEAN)
        self.norm_std = list(IMAGENET_STD)
        self.transform: transforms.Compose = self._build_transform(
            self.input_size, self.norm_mean, self.norm_std
        )
        self.checkpoint_info: Dict[str, Any] = {}
        self.default_threshold: float = config.MAD_DECISION_THRESHOLD
        self.face_detector = FaceDetector.get_instance()
        self._load_model()

    @classmethod
    def get_instance(cls, model_path: Optional[Path] = None) -> "MADService":
        """Get or initialize the singleton MADService instance."""
        if cls._instance is None:
            cls._instance = cls(model_path)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton (useful for checkpoint switching or testing)."""
        cls._instance = None

    def _build_transform(
        self,
        size: int,
        mean: Optional[list] = None,
        std: Optional[list] = None,
    ) -> transforms.Compose:
        """Build deterministic RGB image normalization pipeline (Module 3)."""
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=mean or IMAGENET_MEAN,
                std=std or IMAGENET_STD,
            ),
        ])

    def _validate_bundle_class_mapping(self, bundle: Dict[str, Any]) -> None:
        """Warn or raise if a checkpoint bundle uses an incompatible class mapping."""
        c2i = bundle.get("class_to_index")
        if not isinstance(c2i, dict):
            return
        normalized = {
            str(k).strip().lower().replace(" ", "").replace("_", ""): int(v)
            for k, v in c2i.items()
        }
        if "bonafide" in normalized and "morphed" in normalized:
            if (
                normalized["bonafide"] != CANONICAL_CLASS_TO_INDEX["bonafide"]
                or normalized["morphed"] != CANONICAL_CLASS_TO_INDEX["morphed"]
            ):
                raise ValueError(
                    f"Checkpoint class_to_index {c2i} does not match runtime convention "
                    f"{CANONICAL_CLASS_TO_INDEX} (0=Bona fide, 1=Morphed)."
                )

    def _load_model(self) -> None:
        """Load MAD checkpoint (EfficientNet-B7 or ResNet-50) with strict key matching.

        Supports:
          - Raw ResNet-50 state_dicts (weights.pth @ 256x256)
          - Metadata bundles for ResNet-50 (model.pth @ 224x224)
          - Metadata bundles or raw state_dicts for EfficientNet-B7 (MorphDetect paper)
        """
        if not self.model_path.exists():
            logger.error(
                "Model weights not found at '%s'. System cannot serve MAD predictions.",
                self.model_path,
            )
            self.model = None
            return

        try:
            logger.info("Loading MAD model checkpoint from '%s'...", self.model_path)
            try:
                loaded = torch.load(self.model_path, map_location=self.device, weights_only=True)
            except TypeError:
                loaded = torch.load(self.model_path, map_location=self.device)

            metadata: Dict[str, Any] = {}
            if isinstance(loaded, dict) and "model_state_dict" in loaded:
                metadata = loaded
                self._validate_bundle_class_mapping(metadata)
                state_dict = loaded["model_state_dict"]
            elif isinstance(loaded, dict):
                state_dict = loaded
            else:
                raise ValueError("Unsupported checkpoint format; expected state_dict or bundle dict.")

            arch, simple_head = detect_architecture_from_state_dict(
                state_dict, metadata=metadata, forced_arch=self.forced_architecture
            )
            self.architecture = arch

            # Determine native input resolution
            if "input_size" in metadata and metadata["input_size"] is not None:
                self.input_size = int(metadata["input_size"])
            elif arch == ARCH_EFFICIENTNET_B7:
                self.input_size = config.EFFICIENTNET_B7_INPUT_SIZE
            elif metadata:
                self.input_size = 224
            else:
                self.input_size = DEFAULT_INPUT_SIZES.get(arch, 256)

            # Determine normalization mean/std
            norm = metadata.get("normalization")
            if isinstance(norm, dict) and "mean" in norm and "std" in norm:
                self.norm_mean = [float(x) for x in norm["mean"]]
                self.norm_std = [float(x) for x in norm["std"]]
            else:
                self.norm_mean = list(IMAGENET_MEAN)
                self.norm_std = list(IMAGENET_STD)

            self.transform = self._build_transform(self.input_size, self.norm_mean, self.norm_std)

            net = build_mad_model(arch, pretrained=False, simple_head=simple_head)
            net.load_state_dict(state_dict, strict=True)
            net = net.to(self.device)
            net.eval()
            self.model = net

            # Adopt validation-calibrated EER threshold from checkpoint unless overridden by env var
            raw_eer_t = metadata.get("eer_threshold")
            eer_threshold_pct: Optional[float] = None
            if raw_eer_t is not None:
                try:
                    t_val = float(raw_eer_t)
                    t_pct = t_val * 100.0 if 0.0 < t_val <= 1.0 else t_val
                    if 0.5 <= t_pct <= 99.5:
                        eer_threshold_pct = round(t_pct, 2)
                except (TypeError, ValueError):
                    eer_threshold_pct = None

            if eer_threshold_pct is not None and not config.MAD_THRESHOLD_EXPLICIT:
                self.default_threshold = eer_threshold_pct
            else:
                self.default_threshold = config.MAD_DECISION_THRESHOLD

            display_arch = ARCH_DISPLAY_NAMES.get(arch, arch)
            self.checkpoint_info = {
                "architecture": display_arch,
                "architecture_id": arch,
                "epoch": metadata.get("epoch"),
                "best_val_eer": metadata.get("best_val_eer"),
                "eer_threshold_pct": eer_threshold_pct,
                "default_threshold_pct": self.default_threshold,
                "metrics": metadata.get("metrics"),
                "input_size": self.input_size,
                "normalization": {"mean": self.norm_mean, "std": self.norm_std},
                "filename": self.model_path.name,
            }

            logger.info(
                "Successfully loaded MAD model (%s | %s | input_size=%dx%d | threshold=%.2f%%) on %s",
                self.checkpoint_info.get("filename"),
                display_arch,
                self.input_size,
                self.input_size,
                self.default_threshold,
                self.device,
            )
        except Exception as exc:
            logger.error("Failed to load model weights: %s", exc, exc_info=True)
            self.model = None

    @property
    def is_ready(self) -> bool:
        """Check if model is loaded and ready for inference."""
        return self.model is not None

    def generate_gradcam(
        self,
        image_input: Image.Image,
        predicted_class: int,
    ) -> Optional[Tuple[str, str]]:
        """Compute architecture-agnostic Grad-CAM heatmap overlay.

        Targets:
          - EfficientNet-B7: features[-1] (final Conv2dNormActivation block)
          - ResNet-50: layer4[-1] (final bottleneck block)

        Returns (original_base64, overlay_base64) data URIs or None.
        """
        if self.model is None:
            return None

        try:
            rgb_input = image_input.convert("RGB")
            target_layer = get_gradcam_target_layer(self.model, self.architecture)

            activations: list[torch.Tensor] = []
            gradients: list[torch.Tensor] = []

            def forward_hook(_module: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                activations.append(out)
                out.register_hook(lambda grad: gradients.append(grad))

            handle = target_layer.register_forward_hook(forward_hook)

            input_tensor = cast(torch.Tensor, self.transform(rgb_input)).unsqueeze(0).to(self.device)

            self.model.eval()
            self.model.zero_grad()
            logits = self.model(input_tensor)
            target_score = logits[0, predicted_class]
            target_score.backward()
            handle.remove()

            if not activations or not gradients:
                return None

            act = activations[0].detach()
            grad = gradients[0].detach()

            # Global average pooling of gradients
            weights = torch.mean(grad, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * act, dim=1, keepdim=True)
            cam = torch.relu(cam)

            cam_min, cam_max = cam.min().item(), cam.max().item()
            if cam_max - cam_min > 1e-8:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = torch.zeros_like(cam)

            orig_w, orig_h = rgb_input.size
            cam_upsampled = torch.nn.functional.interpolate(
                cam,
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )
            heatmap_np = cam_upsampled[0, 0].cpu().numpy()

            # Pure numpy Jet colormap
            x = np.clip(heatmap_np, 0.0, 1.0)
            r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
            g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
            b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
            heatmap_rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
            heatmap_img = Image.fromarray(heatmap_rgb)

            # Blend with original/aligned image
            overlay_img = Image.blend(rgb_input, heatmap_img, alpha=0.45)

            orig_b64 = _encode_pil_jpeg_data_uri(rgb_input)
            overlay_b64 = _encode_pil_jpeg_data_uri(overlay_img)

            self.model.zero_grad()
            return orig_b64, overlay_b64
        except Exception as exc:
            logger.warning("Grad-CAM generation issue: %s", exc)
            if self.model is not None:
                self.model.zero_grad()
            return None

    def preprocess_face(
        self,
        image_input: Image.Image,
        align_face: Optional[bool] = None,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        """Run Modules 1 & 2 (Face Detection + Eye-Coordinate Alignment).

        Returns (image_for_inference, alignment_report).
        If alignment is disabled or no face is found, safely falls back to the full RGB image.
        """
        rgb_image = image_input.convert("RGB")
        use_alignment = config.ENABLE_FACE_ALIGNMENT if align_face is None else bool(align_face)

        if not use_alignment:
            return rgb_image, {
                "enabled": False,
                "face_detected": None,
                "face_count": None,
                "aligned": False,
                "alignment_method": "disabled",
                "status": "skipped",
                "message": "Face alignment skipped; using full RGB image.",
                "eye_coords": None,
                "roll_angle_deg": None,
                "bbox": None,
            }

        aligned_crop, report = self.face_detector.align_face(
            rgb_image, output_size=self.input_size
        )
        report["enabled"] = True

        if aligned_crop is not None:
            return aligned_crop, report

        # Graceful fallback when no face is found (e.g., tightly cropped or non-standard image)
        report["alignment_method"] = "fallback_full_image"
        report["message"] = (
            "No frontal face localized by detector; falling back to full RGB image."
        )
        return rgb_image, report

    def classify_image(
        self,
        image_input: Image.Image,
        threshold: Optional[float] = None,
        compute_gradcam: bool = True,
        align_face: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run end-to-end MorphDetect pipeline on a PIL image.

        Steps (matching MorphDetect paper Page 3):
          1. Face Detection & Eye-Coordinate Cropping/Alignment (optional, enabled by default)
          2. Resize & ImageNet Normalization
          3. Feature Extraction & Fully Connected Classification (Raw Logits)
          4. Softmax Probability Scoring & Anomaly Level
          5. Grad-CAM Explainability Overlay

        Args:
            image_input: PIL image.
            threshold: Morphed probability decision threshold in % (default 50.0).
            compute_gradcam: Whether to compute Grad-CAM heatmap.
            align_face: Override face detection & eye-alignment toggle (None -> config default).
        """
        if self.model is None:
            raise RuntimeError("classify_image called without loaded model weights")

        rgb_original = image_input.convert("RGB")
        decision_threshold = threshold if threshold is not None else self.default_threshold

        # Modules 1 & 2: Face Detection + Eye-Coordinate Alignment
        inference_img, align_report = self.preprocess_face(rgb_original, align_face=align_face)

        # Module 3: Normalization
        input_tensor = cast(torch.Tensor, self.transform(inference_img)).unsqueeze(0).to(self.device)

        # Modules 4, 5, 6: Feature Extraction -> Logits -> Softmax
        with torch.no_grad():
            output = self.model(input_tensor)
            raw_logits = [float(output[0, 0].item()), float(output[0, 1].item())]
            probabilities = torch.softmax(output, dim=1)[0]

        bonafide_prob_01 = float(probabilities[0].item())
        morphed_prob_01 = float(probabilities[1].item())
        bonafide_prob = bonafide_prob_01 * 100.0
        morphed_prob = morphed_prob_01 * 100.0

        is_morphed = morphed_prob >= decision_threshold
        if is_morphed:
            label = "Morphed"
            confidence = morphed_prob
            pred_class_for_cam = 1
        else:
            label = "Bona fide"
            confidence = bonafide_prob
            pred_class_for_cam = 0

        anomaly_score = compute_anomaly_level(morphed_prob)
        display_arch = ARCH_DISPLAY_NAMES.get(self.architecture, self.architecture)

        result: Dict[str, Any] = {
            "status": "Complete",
            "label": label,
            "verdict": label,
            "morph_detected": "YES" if is_morphed else "NO",
            "is_morphed": is_morphed,
            "confidence": confidence,
            "confidence_score": round(confidence, 2),
            "anomaly_score": anomaly_score,
            "bonafide_prob": bonafide_prob,
            "morphed_prob": morphed_prob,
            "probabilities": {
                "bonafide": round(bonafide_prob_01, 6),
                "morphed": round(morphed_prob_01, 6),
            },
            "raw_logits": [round(raw_logits[0], 6), round(raw_logits[1], 6)],
            "threshold_used": decision_threshold,
            "input_size": self.input_size,
            "checkpoint": self.checkpoint_info.get("filename", "unknown"),
            "architecture": display_arch,
            "architecture_id": self.architecture,
            "face_alignment": align_report,
            "original_preview": None,
            "aligned_preview": None,
            "gradcam_overlay": None,
        }

        if compute_gradcam:
            try:
                cam_data = self.generate_gradcam(inference_img, pred_class_for_cam)
                if cam_data:
                    result["original_preview"] = _encode_pil_jpeg_data_uri(rgb_original)
                    if align_report.get("alignment_method") in ("eye_coordinates", "bbox_crop"):
                        result["aligned_preview"] = cam_data[0]
                    result["gradcam_overlay"] = cam_data[1]
            except Exception as exc:
                logger.warning("Grad-CAM generation skipped: %s", exc)

        return result
