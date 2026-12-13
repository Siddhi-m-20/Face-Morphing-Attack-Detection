"""
Biometric Morphing Attack Detection (MAD) Evaluation Metrics.

Implements ISO/IEC 30107-3 and NIST FRVT Morphing (Ngan et al., 2020) evaluation
metrics referenced in the MorphDetect paper:
  - APCER (Attack Presentation Classification Error Rate): FN / (TP + FN)
  - BPCER (Bona Fide Presentation Classification Error Rate): FP / (TN + FP)
  - ACER  (Average Classification Error Rate): (APCER + BPCER) / 2
  - EER   (Equal Error Rate where APCER == BPCER) + operating threshold
  - BPCER @ APCER = 1%, 5%, 10%
  - ROC-AUC, DET curve coordinates, Accuracy, Balanced Accuracy, Precision, Recall, F1

Convention:
  - y_true == 0 -> Bona fide (genuine)
  - y_true == 1 -> Morphed (attack presentation)
  - y_scores in [0, 1] -> continuous probability of class 1 (Morphed)
"""

from typing import Any, Dict, Tuple

import numpy as np


def _validate_inputs(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_scores, dtype=np.float64).ravel()
    if yt.shape[0] != ys.shape[0]:
        raise ValueError(f"Length mismatch: y_true ({yt.shape[0]}) vs y_scores ({ys.shape[0]}).")
    if yt.shape[0] == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if not np.all((yt == 0) | (yt == 1)):
        raise ValueError("y_true must contain only binary labels 0 (bona fide) and 1 (morphed).")
    return yt, ys


def compute_confusion_counts(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, int]:
    """Compute TN, FP, FN, TP at the specified decision threshold (attack if score >= threshold)."""
    yt, ys = _validate_inputs(y_true, y_scores)
    yp = (ys >= threshold).astype(np.int64)
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def compute_roc_det_curves(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute exact threshold sweep for ROC (FPR, TPR) and DET (BPCER, APCER) curves.

    Ordered by descending threshold (strictest attack threshold -> most permissive):
      - BPCER (= FPR) increases monotonically from 0 -> 1
      - APCER (= FNR = 1 - TPR) decreases monotonically from 1 -> 0
    """
    yt, ys = _validate_inputs(y_true, y_scores)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both bona fide (0) and morphed (1) classes are required for ROC/DET curves.")

    # Sort scores descending
    order = np.argsort(-ys, kind="mergesort")
    ys_sorted = ys[order]
    yt_sorted = yt[order]

    # Distinct score change indices
    distinct_idx = np.where(np.diff(ys_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, yt_sorted.size - 1]

    tps = np.cumsum(yt_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    thresholds = ys_sorted[threshold_idxs]

    # Prepend (+inf) operating point where nothing is classified as attack (TP=0, FP=0)
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    thresholds = np.r_[thresholds[0] + 1.0, thresholds]

    tpr = tps / float(n_pos)
    fpr = fps / float(n_neg)  # BPCER
    fnr = 1.0 - tpr           # APCER

    return {
        "thresholds": thresholds,
        "fpr": fpr,
        "tpr": tpr,
        "bpcer": fpr,
        "apcer": fnr,
    }


def compute_eer(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> Tuple[float, float]:
    """Compute Equal Error Rate (EER) and its operating threshold via linear interpolation."""
    curves = compute_roc_det_curves(y_true, y_scores)
    bpcer = curves["bpcer"]
    apcer = curves["apcer"]
    thresholds = curves["thresholds"]

    diff = bpcer - apcer  # goes from -1 to +1 monotonically
    zero_idx = np.where(diff >= 0.0)[0]
    if zero_idx.size == 0:
        return float(apcer[-1]), float(thresholds[-1])

    idx = int(zero_idx[0])
    if idx == 0 or diff[idx] == 0.0:
        return float(0.5 * (bpcer[idx] + apcer[idx])), float(thresholds[idx])

    # Linear interpolation between idx-1 (diff < 0) and idx (diff >= 0)
    d0, d1 = float(diff[idx - 1]), float(diff[idx])
    denom = d1 - d0
    alpha = (-d0 / denom) if abs(denom) > 1e-12 else 0.5
    eer = float(bpcer[idx - 1] + alpha * (bpcer[idx] - bpcer[idx - 1]))
    eer_thresh = float(thresholds[idx - 1] + alpha * (thresholds[idx] - thresholds[idx - 1]))
    return eer, eer_thresh


def compute_bpcer_at_apcer(
    apcer_curve: np.ndarray,
    bpcer_curve: np.ndarray,
    target_apcer: float,
) -> float:
    """Return lowest BPCER achievable at APCER <= target_apcer."""
    valid = np.where(apcer_curve <= target_apcer)[0]
    if valid.size == 0:
        return 1.0
    return float(np.min(bpcer_curve[valid]))


def compute_biometric_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute full suite of biometric MAD + classification metrics.

    Returns a JSON-serializable dictionary with ISO/IEC 30107-3 rates, EER, ROC-AUC,
    confusion matrix, and standard classification metrics.
    """
    yt, ys = _validate_inputs(y_true, y_scores)
    counts = compute_confusion_counts(yt, ys, threshold=threshold)
    tn, fp, fn, tp = counts["tn"], counts["fp"], counts["fn"], counts["tp"]
    total = tn + fp + fn + tp

    n_bonafide = tn + fp
    n_morphed = tp + fn

    apcer = float(fn / n_morphed) if n_morphed > 0 else 0.0
    bpcer = float(fp / n_bonafide) if n_bonafide > 0 else 0.0
    acer = 0.5 * (apcer + bpcer)

    accuracy = float((tp + tn) / total) if total > 0 else 0.0
    tpr = float(tp / n_morphed) if n_morphed > 0 else 0.0
    tnr = float(tn / n_bonafide) if n_bonafide > 0 else 0.0
    balanced_accuracy = 0.5 * (tpr + tnr)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = tpr
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    result: Dict[str, Any] = {
        "convention": "ISO/IEC 30107-3 (0=bona_fide, 1=morphed; APCER=FN/(TP+FN), BPCER=FP/(TN+FP))",
        "threshold": float(threshold),
        "samples": {
            "total": total,
            "bonafide": n_bonafide,
            "morphed": n_morphed,
        },
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "counts": counts,
        "apcer": round(apcer, 6),
        "bpcer": round(bpcer, 6),
        "acer": round(acer, 6),
        "accuracy": round(accuracy, 6),
        "balanced_accuracy": round(balanced_accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }

    if n_bonafide > 0 and n_morphed > 0:
        curves = compute_roc_det_curves(yt, ys)
        _trapz = getattr(np, "trapezoid", None) or np.trapz
        roc_auc = float(_trapz(curves["tpr"], curves["fpr"]))
        eer, eer_thresh = compute_eer(yt, ys)
        result["roc_auc"] = round(roc_auc, 6)
        result["eer"] = round(eer, 6)
        result["eer_threshold"] = round(eer_thresh, 6)
        result["bpcer_at_apcer_1pct"] = round(
            compute_bpcer_at_apcer(curves["apcer"], curves["bpcer"], 0.01), 6
        )
        result["bpcer_at_apcer_5pct"] = round(
            compute_bpcer_at_apcer(curves["apcer"], curves["bpcer"], 0.05), 6
        )
        result["bpcer_at_apcer_10pct"] = round(
            compute_bpcer_at_apcer(curves["apcer"], curves["bpcer"], 0.10), 6
        )
    else:
        result["roc_auc"] = None
        result["eer"] = None
        result["eer_threshold"] = None
        result["bpcer_at_apcer_1pct"] = None
        result["bpcer_at_apcer_5pct"] = None
        result["bpcer_at_apcer_10pct"] = None

    return result
