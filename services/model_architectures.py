"""
Model Architecture Factory for Morphing Attack Detection (MAD).

Supports:
  - EfficientNet-B7 (MorphDetect paper primary backbone — IJSRET 2025)
  - ResNet-50 (Existing project baseline checkpoints: weights.pth & model.pth)

Provides unified model construction, checkpoint architecture auto-detection,
standardized checkpoint bundling, and architecture-specific Grad-CAM target layers.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, cast

import torch
import torch.nn as nn
from torchvision import models

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

ARCH_RESNET50 = "resnet50"
ARCH_EFFICIENTNET_B7 = "efficientnet_b7"
ARCH_CONVNEXT_TINY = "convnext_tiny"

ARCH_DISPLAY_NAMES = {
    ARCH_RESNET50: "ResNet-50",
    ARCH_EFFICIENTNET_B7: "EfficientNet-B7",
    ARCH_CONVNEXT_TINY: "ConvNeXt-Tiny",
}

DEFAULT_INPUT_SIZES = {
    ARCH_RESNET50: 256,
    ARCH_EFFICIENTNET_B7: 380,
    ARCH_CONVNEXT_TINY: 256,
}

CANONICAL_CLASS_TO_INDEX = {"bonafide": 0, "morphed": 1}


def normalize_arch_name(name: Optional[str]) -> str:
    """Normalize architecture names such as 'EfficientNet-B7' or 'ResNet50'."""
    if not name:
        return "auto"
    cleaned = name.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in ("convnext_tiny", "convnexttiny", "convnext"):
        return ARCH_CONVNEXT_TINY
    if cleaned in ("efficientnet_b7", "efficientnetb7", "effnet_b7", "effnetb7", "b7"):
        return ARCH_EFFICIENTNET_B7
    if cleaned in ("resnet50", "resnet_50", "rn50"):
        return ARCH_RESNET50
    if cleaned == "auto":
        return "auto"
    raise ValueError(f"Unsupported MAD architecture: '{name}'. Expected 'convnext_tiny', 'efficientnet_b7', or 'resnet50'.")


def build_resnet50_mad(
    pretrained: bool = False,
    dropout: float = 0.3,
    num_classes: int = 2,
) -> nn.Module:
    """Build ResNet-50 with the 2-layer MLP head used by weights.pth and model.pth."""
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    net = models.resnet50(weights=weights)
    num_ftrs = net.fc.in_features
    cast(nn.Module, net).fc = nn.Sequential(
        nn.Linear(num_ftrs, 512),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(512, num_classes),
    )
    return net


def build_convnext_tiny_mad(
    pretrained: bool = False,
    dropout: float = 0.4,
    num_classes: int = 2,
) -> nn.Module:
    """Build ConvNeXt-Tiny S-MAD classifier with the 2-layer GELU MLP head."""
    weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.convnext_tiny(weights=weights)
    in_features = cast(nn.Linear, net.classifier[2]).in_features
    net.classifier[2] = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.GELU(),
        nn.Dropout(p=dropout),
        nn.Linear(512, num_classes),
    )
    return net


def build_efficientnet_b7_mad(
    pretrained: bool = False,
    dropout: float = 0.4,
    num_classes: int = 2,
    simple_head: bool = False,
) -> nn.Module:
    """Build EfficientNet-B7 S-MAD classifier as described in the MorphDetect paper.

    Backbone extracts 2560-d high-dimensional features; classification head maps
    features to binary logits [Bona fide (0), Morphed (1)] followed by Softmax at inference.
    """
    weights = models.EfficientNet_B7_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.efficientnet_b7(weights=weights)
    in_features = cast(nn.Linear, net.classifier[1]).in_features  # 2560

    if simple_head:
        net.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
    else:
        net.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )
    return net


def detect_architecture_from_state_dict(
    state_dict: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
    forced_arch: str = "auto",
) -> Tuple[str, bool]:
    """Detect (architecture, simple_head) from checkpoint metadata and tensor keys."""
    forced = normalize_arch_name(forced_arch)
    meta_arch = None
    if metadata and metadata.get("architecture"):
        try:
            meta_arch = normalize_arch_name(str(metadata["architecture"]))
        except ValueError:
            meta_arch = None

    keys = list(state_dict.keys())
    has_convnext_keys = any("layer_scale" in k for k in keys) or any(
        k.startswith("classifier.2.") for k in keys
    )
    has_effnet_keys = (not has_convnext_keys) and any(
        k.startswith("features.") for k in keys
    ) and any(k.startswith("classifier.") for k in keys)
    has_resnet_keys = any(k.startswith("layer4.") for k in keys) and any(
        k.startswith("fc.") for k in keys
    )

    if forced != "auto":
        arch = forced
    elif has_convnext_keys or meta_arch == ARCH_CONVNEXT_TINY:
        arch = ARCH_CONVNEXT_TINY
    elif has_effnet_keys:
        arch = ARCH_EFFICIENTNET_B7
    elif has_resnet_keys:
        arch = ARCH_RESNET50
    elif meta_arch and meta_arch != "auto":
        arch = meta_arch
    else:
        arch = ARCH_RESNET50

    simple_head = False
    if arch == ARCH_EFFICIENTNET_B7:
        # Distinguish simple [Dropout, Linear(2560, 2)] vs MLP [Dropout, Linear(2560, 512), ReLU, Dropout, Linear(512, 2)]
        if "classifier.4.weight" in state_dict:
            simple_head = False
        elif "classifier.1.weight" in state_dict:
            out_dim = int(state_dict["classifier.1.weight"].shape[0])
            simple_head = out_dim == 2

    return arch, simple_head


def build_mad_model(
    architecture: str,
    pretrained: bool = False,
    simple_head: bool = False,
    dropout: Optional[float] = None,
    num_classes: int = 2,
) -> nn.Module:
    """Construct a MAD model by normalized architecture name."""
    arch = normalize_arch_name(architecture)
    if arch == ARCH_CONVNEXT_TINY:
        return build_convnext_tiny_mad(
            pretrained=pretrained,
            dropout=dropout if dropout is not None else 0.4,
            num_classes=num_classes,
        )
    if arch == ARCH_EFFICIENTNET_B7:
        return build_efficientnet_b7_mad(
            pretrained=pretrained,
            dropout=dropout if dropout is not None else 0.4,
            num_classes=num_classes,
            simple_head=simple_head,
        )
    if arch == ARCH_RESNET50:
        return build_resnet50_mad(
            pretrained=pretrained,
            dropout=dropout if dropout is not None else 0.3,
            num_classes=num_classes,
        )
    raise ValueError(f"Cannot build model for architecture '{architecture}'.")


def get_gradcam_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    """Return the final convolutional feature layer for Grad-CAM visualization."""
    arch = normalize_arch_name(architecture)
    if arch == ARCH_CONVNEXT_TINY:
        convnext = cast(models.ConvNeXt, model)
        return convnext.features[-1]
    if arch == ARCH_EFFICIENTNET_B7:
        effnet = cast(models.EfficientNet, model)
        return effnet.features[-1]
    if arch == ARCH_RESNET50:
        resnet = cast(models.ResNet, model)
        return resnet.layer4[-1]
    raise ValueError(f"No Grad-CAM target layer configured for '{architecture}'.")


def save_mad_checkpoint(
    path: Path,
    model: nn.Module,
    architecture: str,
    input_size: int,
    epoch: int = 0,
    metrics: Optional[Dict[str, Any]] = None,
    training_config: Optional[Dict[str, Any]] = None,
    mean: Optional[list] = None,
    std: Optional[list] = None,
) -> Path:
    """Save a self-describing MAD checkpoint bundle compatible with MADService."""
    arch = normalize_arch_name(architecture)
    bundle: Dict[str, Any] = {
        "architecture": ARCH_DISPLAY_NAMES.get(arch, arch),
        "architecture_id": arch,
        "input_size": int(input_size),
        "normalization": {
            "mean": mean or list(IMAGENET_MEAN),
            "std": std or list(IMAGENET_STD),
        },
        "class_to_index": dict(CANONICAL_CLASS_TO_INDEX),
        "epoch": int(epoch),
        "metrics": metrics or {},
        "training_config": training_config or {},
        "model_state_dict": model.state_dict(),
    }
    if metrics and metrics.get("eer") is not None:
        bundle["best_val_eer"] = float(metrics["eer"])

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, path)
    return path
