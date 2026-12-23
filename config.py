"""
Centralized Configuration for Morphing Attack Detection (MAD) Application.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Checkpoint settings:
# Default to weights_40k_3m_noblend.pth (ConvNeXt-Tiny @ 256x256 with calibrated EER metadata),
# also auto-detecting ResNet-50 and EfficientNet-B7 checkpoints.
MODEL_FILENAME = os.getenv("MAD_MODEL_PATH", "weights_40k_3m_noblend.pth")
MODEL_PATH = Path(MODEL_FILENAME) if Path(MODEL_FILENAME).is_absolute() else (BASE_DIR / MODEL_FILENAME)

# Architecture selection: "auto" detects from checkpoint metadata/keys,
# or force "convnext_tiny" / "resnet50" / "efficientnet_b7".
MAD_ARCHITECTURE = os.getenv("MAD_ARCHITECTURE", "auto").strip().lower()
EFFICIENTNET_B7_INPUT_SIZE = int(os.getenv("EFFICIENTNET_INPUT_SIZE", "380"))

# Preprocessing: Face Detection + Eye-Coordinate Cropping & Alignment (Morph Detect Paper Module 1-2)
ENABLE_FACE_ALIGNMENT = os.getenv("ENABLE_FACE_ALIGNMENT", "true").lower() in ("true", "1", "yes")
FACE_ALIGN_DESIRED_LEFT_EYE = (0.34, 0.36)

# Database path for audit & prediction history
DB_PATH = BASE_DIR / "database" / "mad_history.db"

# Upload and structural validation limits
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB limit
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
MIN_IMAGE_BYTES = 100
MIN_IMAGE_DIMENSION = 32

# Thresholds
# MAD: Morphed probability threshold above which image is flagged as Potential Morphing Attack.
# If MAD_THRESHOLD is not explicitly set in the environment and a checkpoint carries a
# validation-calibrated eer_threshold, MADService uses that calibrated threshold automatically.
MAD_THRESHOLD_EXPLICIT = "MAD_THRESHOLD" in os.environ
MAD_DECISION_THRESHOLD = float(os.getenv("MAD_THRESHOLD", "50.0"))

# Face image privacy: NEVER store raw biometric faces on disk by default
STORE_RAW_IMAGES = False

# Class mapping (0 -> Bona fide, 1 -> Morphed)
CLASSES = {
    0: "Bona fide",
    1: "Morphed",
}

# Flask and Hardware settings
DEVICE = os.getenv("DEVICE", "cpu")
SECRET_KEY = os.getenv("SECRET_KEY", "mad-facial-morph-dev-key-change-in-prod")
DEBUG = os.getenv("FLASK_DEBUG", "false").lower() in ("true", "1")
# SSMD dataset paths for Morphing Attack Detection
_local_ssmd_candidate = BASE_DIR.parent / "Morphed_Dataset" / "SSMD"
_default_ssmd_root = (
    str(_local_ssmd_candidate)
    if _local_ssmd_candidate.exists()
    else "/kaggle/input/datasets/mariamalzein/ssmd-set/SSMD"
)
SSMD_ROOT = os.getenv("SSMD_ROOT", _default_ssmd_root)
MORPH_TRAIN = os.path.join(SSMD_ROOT, "m15k_t")
MORPH_EVAL  = os.path.join(SSMD_ROOT, "m15k_e")
BONAFIDE_TRAIN = os.path.join(SSMD_ROOT, "os25k_bf_t")
BONAFIDE_EVAL  = os.path.join(SSMD_ROOT, "os25k_bf_e")
