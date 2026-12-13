"""
Unit and integration tests for MAD service, image validation, preprocessing, and Grad-CAM.
"""

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import config
from services.face_detection import FaceDetector
from services.mad_service import MADService, allowed_file, validate_image_bytes
from services.metrics import compute_biometric_metrics
from services.model_architectures import (
    ARCH_EFFICIENTNET_B7,
    build_efficientnet_b7_mad,
    save_mad_checkpoint,
)


class TestMADService(unittest.TestCase):
    """Test MAD Service components and model behavior."""

    @classmethod
    def setUpClass(cls):
        cls.mad = MADService.get_instance()
        cls.detector = FaceDetector.get_instance()

    def test_checkpoint_loaded(self):
        """Verify model weights are loaded and network is in eval mode."""
        self.assertTrue(self.mad.is_ready, "MAD model should be loaded and ready")
        self.assertIsNotNone(self.mad.model)
        self.assertFalse(self.mad.model.training, "Model should be in evaluation mode")

    def test_allowed_file(self):
        """Test allowed file extensions."""
        self.assertTrue(allowed_file("sample.jpg"))
        self.assertTrue(allowed_file("test.PNG"))
        self.assertTrue(allowed_file("face.jpeg"))
        self.assertTrue(allowed_file("avatar.webp"))
        self.assertFalse(allowed_file("script.py"))
        self.assertFalse(allowed_file("malicious.exe"))
        self.assertFalse(allowed_file("no_extension"))

    def test_validate_image_bytes(self):
        """Test structural byte validation."""
        # 1. Too small bytes
        err = validate_image_bytes(b"short")
        self.assertIsNotNone(err)
        self.assertIn("too small", err.lower())

        # 2. Corrupted bytes
        corrupted = b"\xff\xd8\xff\xe0" + b"\x00" * 200
        err = validate_image_bytes(corrupted)
        self.assertIsNotNone(err)

        # 3. Tiny dimensions (< 32x32)
        tiny_img = Image.new("RGB", (16, 16), color="red")
        tiny_buf = io.BytesIO()
        tiny_img.save(tiny_buf, format="JPEG")
        err = validate_image_bytes(tiny_buf.getvalue())
        self.assertIsNotNone(err)
        self.assertIn("too small", err.lower())

        # 4. Valid synthetic image
        valid_img = Image.new("RGB", (256, 256), color="blue")
        buf = io.BytesIO()
        valid_img.save(buf, format="JPEG")
        err = validate_image_bytes(buf.getvalue())
        self.assertIsNone(err)

    def test_classify_image_and_gradcam(self):
        """Test forward inference and Grad-CAM generation."""
        img = Image.new("RGB", (256, 256), color=(120, 150, 180))
        result = self.mad.classify_image(img, compute_gradcam=True)

        self.assertIn("label", result)
        self.assertIn("confidence", result)
        self.assertIn("bonafide_prob", result)
        self.assertIn("morphed_prob", result)
        self.assertIn("verdict", result)

        # Probability sum should be ~100%
        prob_sum = result["bonafide_prob"] + result["morphed_prob"]
        self.assertAlmostEqual(prob_sum, 100.0, delta=0.5)

        # Grad-CAM should generate valid data URIs
        self.assertIsNotNone(result.get("original_preview"))
        self.assertIsNotNone(result.get("gradcam_overlay"))
        self.assertTrue(result["gradcam_overlay"].startswith("data:image/jpeg;base64,"))

    def test_threshold_logic(self):
        """Test configurable threshold classification behavior."""
        img = Image.new("RGB", (256, 256), color=(200, 100, 50))

        # Extreme threshold 99.9% -> should classify as Bona fide unless morph prob is >= 99.9%
        res_high_thresh = self.mad.classify_image(img, threshold=99.9, compute_gradcam=False)
        if res_high_thresh["morphed_prob"] < 99.9:
            self.assertEqual(res_high_thresh["label"], "Bona fide")

        # Low threshold 0.1% -> should classify as Morphed if morph prob is >= 0.1%
        res_low_thresh = self.mad.classify_image(img, threshold=0.1, compute_gradcam=False)
        if res_low_thresh["morphed_prob"] >= 0.1:
            self.assertEqual(res_low_thresh["label"], "Morphed")

    def test_efficientnet_b7_checkpoint_load_infer_and_gradcam(self):
        """Test EfficientNet-B7 MorphDetect bundle save/load, softmax scoring, and Grad-CAM."""
        net = build_efficientnet_b7_mad(pretrained=False, dropout=0.4)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "efficientnet_b7_test.pth"
            save_mad_checkpoint(
                path=ckpt_path,
                model=net,
                architecture=ARCH_EFFICIENTNET_B7,
                input_size=224,
                epoch=1,
                metrics={"eer": 0.05},
            )
            eff_service = MADService(model_path=ckpt_path)
            self.assertTrue(eff_service.is_ready)
            self.assertEqual(eff_service.architecture, ARCH_EFFICIENTNET_B7)
            self.assertEqual(eff_service.input_size, 224)
            self.assertEqual(eff_service.checkpoint_info["architecture"], "EfficientNet-B7")

            img = Image.new("RGB", (224, 224), color=(110, 140, 170))
            result = eff_service.classify_image(img, compute_gradcam=True, align_face=False)
            self.assertEqual(result["status"], "Complete")
            self.assertEqual(result["architecture"], "EfficientNet-B7")
            self.assertIn(result["morph_detected"], ("YES", "NO"))
            self.assertIn(result["anomaly_score"], ("Low", "Moderate", "High"))
            self.assertEqual(len(result["raw_logits"]), 2)
            self.assertAlmostEqual(
                result["probabilities"]["bonafide"] + result["probabilities"]["morphed"],
                1.0,
                places=4,
            )
            self.assertIsNotNone(result["gradcam_overlay"])
            self.assertTrue(result["gradcam_overlay"].startswith("data:image/jpeg;base64,"))

    def test_incompatible_class_mapping_rejected(self):
        """Checkpoints with inverted class_to_index must not silently load."""
        net = build_efficientnet_b7_mad(pretrained=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad_mapping.pth"
            torch.save(
                {
                    "architecture": "EfficientNet-B7",
                    "input_size": 224,
                    "class_to_index": {"bonafide": 1, "morphed": 0},
                    "model_state_dict": net.state_dict(),
                },
                bad_path,
            )
            svc = MADService(model_path=bad_path)
            self.assertFalse(svc.is_ready)


class TestFaceServices(unittest.TestCase):
    """Test face detection and alignment services."""

    def test_detector_quality_assessment(self):
        """Test image quality evaluation."""
        detector = FaceDetector.get_instance()
        img = Image.new("RGB", (200, 200), color=(128, 128, 128))
        quality = detector.assess_quality(img)

        self.assertIn("sharpness", quality)
        self.assertIn("brightness", quality)
        self.assertIn("quality_passed", quality)

    def test_face_alignment_fallback_and_real_face(self):
        """Test eye-coordinate alignment graceful fallback and real SSMD face alignment."""
        detector = FaceDetector.get_instance()
        blank = Image.new("RGB", (256, 256), color=(128, 128, 128))
        aligned, report = detector.align_face(blank, output_size=256)
        self.assertIsNone(aligned)
        self.assertEqual(report["alignment_method"], "none")
        self.assertFalse(report["face_detected"])

        bf_eval = Path(config.BONAFIDE_EVAL)
        if bf_eval.is_dir():
            sample = next(bf_eval.glob("*.png"), None)
            if sample is not None:
                with Image.open(sample) as im:
                    crop, rep = detector.align_face(im.convert("RGB"), output_size=256)
                self.assertIsNotNone(crop)
                self.assertTrue(rep["face_detected"])
                self.assertIn(
                    rep["alignment_method"],
                    ("eye_coordinates", "already_aligned_portrait", "already_framed_portrait", "bbox_crop"),
                )
                # Also verify forced eye-coordinate affine warp on a padded/uncropped portrait
                padded = Image.new("RGB", (480, 480), color=(30, 40, 50))
                padded.paste(im.convert("RGB"), (112, 112))
                warped, wrep = detector.align_face(padded, output_size=256)
                self.assertIsNotNone(warped)
                self.assertTrue(wrep["face_detected"])
                self.assertIn(wrep["alignment_method"], ("eye_coordinates", "bbox_crop"))


class TestBiometricMetrics(unittest.TestCase):
    """Test ISO/IEC 30107-3 & NIST FRVT MAD metrics."""

    def test_perfect_separation(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_scores = np.array([0.05, 0.10, 0.15, 0.20, 0.80, 0.85, 0.90, 0.95])
        m = compute_biometric_metrics(y_true, y_scores, threshold=0.5)
        self.assertEqual(m["apcer"], 0.0)
        self.assertEqual(m["bpcer"], 0.0)
        self.assertEqual(m["acer"], 0.0)
        self.assertEqual(m["eer"], 0.0)
        self.assertEqual(m["roc_auc"], 1.0)
        self.assertEqual(m["f1"], 1.0)

    def test_known_error_rates(self):
        # 4 bona fide (1 FP -> BPCER=0.25), 4 morphed (1 FN -> APCER=0.25)
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_scores = np.array([0.1, 0.2, 0.3, 0.7, 0.4, 0.6, 0.8, 0.9])
        m = compute_biometric_metrics(y_true, y_scores, threshold=0.5)
        self.assertAlmostEqual(m["apcer"], 0.25, places=6)
        self.assertAlmostEqual(m["bpcer"], 0.25, places=6)
        self.assertAlmostEqual(m["acer"], 0.25, places=6)
        self.assertEqual(m["confusion_matrix"], [[3, 1], [1, 3]])


if __name__ == "__main__":
    unittest.main()
