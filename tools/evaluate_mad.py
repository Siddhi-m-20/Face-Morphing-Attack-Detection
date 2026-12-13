"""
Reproducible MAD Evaluation CLI (MorphDetect & Baseline Checkpoints).

Evaluates any supported checkpoint (EfficientNet-B7 or ResNet-50) on SSMD
evaluation folders (m15k_e + os25k_bf_e) or a custom dataset directory, producing:
  - metrics.json (APCER, BPCER, ACER, EER, BPCER@APCER, ROC-AUC, F1, Confusion Matrix)
  - predictions.csv (per-image continuous morph scores, logits, alignment status)
  - roc_det_curves.png (ROC + DET biometric error plots)
  - confusion_matrix.png
  - gradcam_samples.png (representative Grad-CAM examples)

Usage:
  python tools/evaluate_mad.py --checkpoint weights.pth --max-per-class 100
  python tools/evaluate_mad.py --checkpoint efficientnet_b7_mad.pth --align-face
"""

import argparse
import base64
import csv
import io
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Ensure repo root is importable when invoked as python tools/evaluate_mad.py
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
from services.mad_service import MADService
from services.metrics import compute_biometric_metrics, compute_roc_det_curves

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def collect_ssmd_eval_samples(
    ssmd_root: Path,
    split: str = "eval",
    max_per_class: int = 0,
    seed: int = 42,
) -> List[Tuple[Path, int]]:
    """Collect (image_path, label) pairs where 0=bonafide, 1=morphed."""
    if split == "eval":
        bf_dir = ssmd_root / "os25k_bf_e"
        m_dir = ssmd_root / "m15k_e"
    elif split == "train":
        bf_dir = ssmd_root / "os25k_bf_t"
        m_dir = ssmd_root / "m15k_t"
    else:
        raise ValueError(f"Unknown split '{split}'. Expected 'eval' or 'train'.")

    if not bf_dir.is_dir() or not m_dir.is_dir():
        raise FileNotFoundError(
            f"Expected SSMD folders not found under '{ssmd_root}': "
            f"bf={bf_dir.exists()}, morph={m_dir.exists()}"
        )

    bf_files = sorted(p for p in bf_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    m_files = sorted(p for p in m_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    rng = random.Random(seed)
    if max_per_class > 0:
        if len(bf_files) > max_per_class:
            bf_files = rng.sample(bf_files, max_per_class)
        if len(m_files) > max_per_class:
            m_files = rng.sample(m_files, max_per_class)

    samples = [(p, 0) for p in bf_files] + [(p, 1) for p in m_files]
    rng.shuffle(samples)
    return samples


def save_plots(
    output_dir: Path,
    y_true: np.ndarray,
    y_scores: np.ndarray,
    metrics: Dict[str, Any],
    title_prefix: str,
) -> None:
    """Save ROC/DET curves and confusion matrix plots."""
    curves = compute_roc_det_curves(y_true, y_scores)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ROC Curve
    axes[0].plot(curves["fpr"], curves["tpr"], lw=2, label=f"AUC = {metrics['roc_auc']:.4f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[0].set_title(f"{title_prefix} — ROC Curve")
    axes[0].set_xlabel("False Positive Rate (BPCER)")
    axes[0].set_ylabel("True Positive Rate (1 - APCER)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right")

    # DET Curve (APCER vs BPCER)
    axes[1].plot(
        curves["apcer"] * 100.0,
        curves["bpcer"] * 100.0,
        lw=2,
        color="#e11d48",
        label=f"EER = {metrics['eer'] * 100:.2f}%",
    )
    axes[1].plot([0, 100], [0, 100], "--", color="gray", lw=1)
    axes[1].set_title(f"{title_prefix} — DET Curve (ISO/IEC 30107-3)")
    axes[1].set_xlabel("APCER (%) — Missed Morph Attacks")
    axes[1].set_ylabel("BPCER (%) — Genuine False Alarms")
    axes[1].set_xlim(0, 100)
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(output_dir / "roc_det_curves.png", dpi=150)
    plt.close(fig)

    # Confusion Matrix
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    labels = ["Bona fide (0)", "Morphed (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"{title_prefix} — Confusion Matrix (t={metrics['threshold']:.2f})")
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            color = "white" if val > cm.max() * 0.5 else "black"
            ax.text(j, i, f"{val:,}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def save_gradcam_panel(
    output_dir: Path,
    mad: MADService,
    records: List[Dict[str, Any]],
    align_face: bool,
) -> None:
    """Generate a documented 4-panel Grad-CAM visualization (TP, TN, FP/hardest, FN/hardest)."""
    bonafide_recs = [r for r in records if r["true_label"] == 0]
    morphed_recs = [r for r in records if r["true_label"] == 1]

    selected: List[Tuple[str, Dict[str, Any]]] = []
    if bonafide_recs:
        bonafide_sorted = sorted(bonafide_recs, key=lambda r: r["morphed_prob_01"])
        selected.append(("Confident Bona Fide", bonafide_sorted[0]))
        if len(bonafide_sorted) > 1:
            selected.append(("Hardest Bona Fide", bonafide_sorted[-1]))
    if morphed_recs:
        morphed_sorted = sorted(morphed_recs, key=lambda r: r["morphed_prob_01"], reverse=True)
        selected.append(("Confident Morph", morphed_sorted[0]))
        if len(morphed_sorted) > 1:
            selected.append(("Hardest Morph", morphed_sorted[-1]))

    if not selected:
        return

    fig, axes = plt.subplots(len(selected), 2, figsize=(8, 3.4 * len(selected)))
    if len(selected) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (tag, rec) in enumerate(selected):
        with Image.open(rec["path"]) as im:
            res = mad.classify_image(im.convert("RGB"), compute_gradcam=True, align_face=align_face)

        orig_uri = res.get("aligned_preview") or res.get("original_preview")
        cam_uri = res.get("gradcam_overlay")
        if orig_uri and cam_uri:
            orig_bytes = base64.b64decode(orig_uri.split(",", 1)[1])
            cam_bytes = base64.b64decode(cam_uri.split(",", 1)[1])
            orig_im = Image.open(io.BytesIO(orig_bytes))
            cam_im = Image.open(io.BytesIO(cam_bytes))

            axes[row_idx, 0].imshow(orig_im)
            axes[row_idx, 0].set_title(f"{tag}\n{Path(rec['path']).name}", fontsize=9)
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(cam_im)
            axes[row_idx, 1].set_title(
                f"Pred: {res['label']} | Morph={res['morphed_prob']:.1f}% | Align={res['face_alignment']['alignment_method']}",
                fontsize=9,
            )
            axes[row_idx, 1].axis("off")

    plt.tight_layout()
    fig.savefig(output_dir / "gradcam_samples.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MAD checkpoint with NIST FRVT metrics.")
    parser.add_argument("--checkpoint", type=str, default=str(config.MODEL_PATH), help="Path to .pth checkpoint.")
    parser.add_argument("--ssmd-root", type=str, default=config.SSMD_ROOT, help="Path to SSMD dataset root.")
    parser.add_argument("--split", type=str, choices=["eval", "train"], default="eval")
    parser.add_argument("--max-per-class", type=int, default=100, help="Samples per class (0 = full split).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold in [0, 1].")
    parser.add_argument("--align-face", action="store_true", help="Enable face detection & eye alignment.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="", help="Output directory for artifacts.")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = REPO_ROOT / ckpt_path

    ssmd_root = Path(args.ssmd_root)
    samples = collect_ssmd_eval_samples(
        ssmd_root, split=args.split, max_per_class=args.max_per_class, seed=args.seed
    )

    mad = MADService(model_path=ckpt_path)
    if not mad.is_ready:
        raise RuntimeError(f"Failed to load MAD checkpoint: {ckpt_path}")

    align_tag = "aligned" if args.align_face else "native"
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else REPO_ROOT / "runs" / f"eval_{ckpt_path.stem}_{args.split}_{align_tag}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Evaluating {ckpt_path.name} ({mad.checkpoint_info['architecture']} @ "
        f"{mad.input_size}x{mad.input_size}) on {len(samples)} SSMD {args.split} images "
        f"(align_face={args.align_face})..."
    )

    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    alignment_counts: Dict[str, int] = {}

    for idx, (img_path, true_label) in enumerate(samples, 1):
        with Image.open(img_path) as im:
            res = mad.classify_image(
                im.convert("RGB"),
                threshold=args.threshold * 100.0,
                compute_gradcam=False,
                align_face=args.align_face,
            )
        method = res["face_alignment"]["alignment_method"]
        alignment_counts[method] = alignment_counts.get(method, 0) + 1
        records.append({
            "path": str(img_path),
            "filename": img_path.name,
            "true_label": true_label,
            "pred_label": 1 if res["is_morphed"] else 0,
            "bonafide_prob_01": res["probabilities"]["bonafide"],
            "morphed_prob_01": res["probabilities"]["morphed"],
            "logit_0": res["raw_logits"][0],
            "logit_1": res["raw_logits"][1],
            "anomaly_score": res["anomaly_score"],
            "alignment_method": method,
            "roll_angle_deg": res["face_alignment"].get("roll_angle_deg"),
        })
        if idx % 50 == 0 or idx == len(samples):
            elapsed = time.perf_counter() - t0
            print(f"  [{idx}/{len(samples)}] elapsed={elapsed:.1f}s ({idx / max(elapsed, 1e-6):.1f} img/s)")

    y_true = np.array([r["true_label"] for r in records], dtype=np.int64)
    y_scores = np.array([r["morphed_prob_01"] for r in records], dtype=np.float64)

    metrics = compute_biometric_metrics(y_true, y_scores, threshold=args.threshold)
    metrics["checkpoint"] = mad.checkpoint_info
    metrics["eval_config"] = {
        "ssmd_root": str(ssmd_root),
        "split": args.split,
        "max_per_class": args.max_per_class,
        "align_face": args.align_face,
        "seed": args.seed,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "alignment_counts": alignment_counts,
    }

    # Save metrics.json
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Save predictions.csv
    csv_path = out_dir / "predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    title_prefix = f"{mad.checkpoint_info['architecture']} ({ckpt_path.name}, {align_tag})"
    save_plots(out_dir, y_true, y_scores, metrics, title_prefix)
    save_gradcam_panel(out_dir, mad, records, align_face=args.align_face)

    print("\n=== Biometric MAD Evaluation Summary ===")
    print(f"  Model:            {mad.checkpoint_info['architecture']} ({ckpt_path.name})")
    print(f"  Samples:          {metrics['samples']['total']} (bf={metrics['samples']['bonafide']}, morph={metrics['samples']['morphed']})")
    print(f"  Accuracy:         {metrics['accuracy'] * 100:.2f}% (Balanced: {metrics['balanced_accuracy'] * 100:.2f}%)")
    print(f"  F1 Score:         {metrics['f1'] * 100:.2f}%")
    print(f"  ROC-AUC:          {metrics['roc_auc']:.5f}")
    print(f"  EER:              {metrics['eer'] * 100:.2f}% (threshold={metrics['eer_threshold']:.4f})")
    print(f"  APCER @ t={args.threshold:.2f}:   {metrics['apcer'] * 100:.2f}%")
    print(f"  BPCER @ t={args.threshold:.2f}:   {metrics['bpcer'] * 100:.2f}%")
    print(f"  ACER  @ t={args.threshold:.2f}:   {metrics['acer'] * 100:.2f}%")
    print(f"  BPCER@APCER=1%:   {metrics['bpcer_at_apcer_1pct'] * 100:.2f}%")
    print(f"  BPCER@APCER=5%:   {metrics['bpcer_at_apcer_5pct'] * 100:.2f}%")
    print(f"  Alignment stats:  {alignment_counts}")
    print(f"  Artifacts saved:  {out_dir}")


if __name__ == "__main__":
    main()
