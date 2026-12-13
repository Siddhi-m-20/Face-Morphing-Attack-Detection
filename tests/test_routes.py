"""
Integration tests for Flask application routes, endpoints, and error handling.
"""

import base64
import io
import tempfile
import unittest
from pathlib import Path
from PIL import Image

import config
from app import create_app
from database.db import get_history


class TestAppRoutes(unittest.TestCase):
    """Test web routes and API endpoints."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_db_path = config.DB_PATH
        config.DB_PATH = Path(self._tmpdir.name) / "test_mad_history.db"
        self.app = create_app({"TESTING": True})
        self.client = self.app.test_client()

    def tearDown(self):
        config.DB_PATH = self._orig_db_path
        self._tmpdir.cleanup()

    def _create_test_image_bytes(self, size=(256, 256), color="blue") -> io.BytesIO:
        img = Image.new("RGB", size, color=color)
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)
        return buf

    def test_single_mad_get(self):
        """GET / should render the index page."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"AI-Powered", response.data)
        self.assertIn(b"Single MAD", response.data)

    def test_single_mad_upload_valid(self):
        """POST / with a valid image file should return 200 and display verdict."""
        img_buf = self._create_test_image_bytes()
        data = {
            "image": (img_buf, "sample_face.jpg"),
        }
        response = self.client.post("/", data=data, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        # Should render classification verdict
        self.assertTrue(b"Bona fide" in response.data or b"Morphed" in response.data)
        self.assertIn(b"Probability Breakdown", response.data)

    def test_single_mad_upload_invalid_extension(self):
        """POST / with invalid extension should return error message."""
        data = {
            "image": (io.BytesIO(b"print('hello')"), "script.py"),
        }
        response = self.client.post("/", data=data, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Unsupported file type", response.data)

    def test_live_screening_routes(self):
        """Test /live page and /api/live/screen endpoint."""
        # 1. GET /live
        get_resp = self.client.get("/live")
        self.assertEqual(get_resp.status_code, 200)
        self.assertIn(b"Live Video Feed", get_resp.data)

        # 2. POST /api/live/screen with dummy base64 frame
        img_buf = self._create_test_image_bytes()
        b64_str = f"data:image/jpeg;base64,{base64.b64encode(img_buf.getvalue()).decode('ascii')}"
        post_resp = self.client.post(
            "/api/live/screen",
            json={"frame": b64_str},
        )
        self.assertEqual(post_resp.status_code, 200)
        json_data = post_resp.get_json()
        self.assertTrue(json_data["success"])
        self.assertIn("status", json_data)

        missing_frame = self.client.post("/api/live/screen", json={})
        self.assertEqual(missing_frame.status_code, 400)
        self.assertFalse(missing_frame.get_json()["success"])

        malformed_frame = self.client.post(
            "/api/live/screen",
            json={"frame": "not-valid-base64"},
        )
        self.assertEqual(malformed_frame.status_code, 200)
        self.assertFalse(malformed_frame.get_json()["success"])

    def test_dashboard_routes(self):
        """Test /dashboard, /api/history, /api/stats, and /api/export-csv."""
        # 1. GET /dashboard
        resp = self.client.get("/dashboard")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Analytics", resp.data)

        # 2. GET /api/history
        resp_hist = self.client.get("/api/history")
        self.assertEqual(resp_hist.status_code, 200)
        hist_data = resp_hist.get_json()
        self.assertIn("records", hist_data)

        # 3. GET /api/export-csv
        resp_csv = self.client.get("/api/export-csv")
        self.assertEqual(resp_csv.status_code, 200)
        self.assertEqual(resp_csv.mimetype, "text/csv")
        self.assertIn(b"Timestamp", resp_csv.data)

    def test_paper_api_analyze_endpoint(self):
        """Test POST /api/analyze (MorphDetect Figure 1) and GET /api/model-info."""
        # 1. Model info endpoint
        info_resp = self.client.get("/api/model-info")
        self.assertEqual(info_resp.status_code, 200)
        info_data = info_resp.get_json()
        self.assertTrue(info_data["model_ready"])
        self.assertIn("EfficientNet-B7", info_data["supported_architectures"])
        self.assertIn("ResNet-50", info_data["supported_architectures"])

        # 2. Valid image upload to POST /api/analyze
        img_buf = self._create_test_image_bytes()
        resp = self.client.post(
            "/api/analyze",
            data={"image": (img_buf, "passport.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertEqual(payload["status"], "Complete")
        self.assertIn(payload["morph_detected"], ("YES", "NO"))
        self.assertIn(payload["anomaly_score"], ("Low", "Moderate", "High"))
        self.assertIn("confidence_score", payload)
        self.assertIn("probabilities", payload)
        self.assertIn("raw_logits", payload)
        self.assertIn("face_alignment", payload)
        self.assertIn("model_info", payload)
        self.assertTrue(payload["gradcam_overlay"].startswith("data:image/jpeg;base64,"))

        # 3. Missing file -> 400
        bad_resp = self.client.post("/api/analyze", data={}, content_type="multipart/form-data")
        self.assertEqual(bad_resp.status_code, 400)
        self.assertEqual(bad_resp.get_json()["status"], "Error")

        # 4. Unsupported extension -> 400
        ext_resp = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(b"not an image"), "bad.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(ext_resp.status_code, 400)

        # 5. Out-of-range threshold -> 400
        bad_thresh = self.client.post(
            "/api/analyze",
            data={"image": (self._create_test_image_bytes(), "ok.jpg"), "threshold": "150"},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_thresh.status_code, 400)

    def test_api_error_handlers_and_security_guards(self):
        """API 404 returns JSON; malformed thresholds/frames return 400; CSV neutralizes formulas."""
        # 1. API 404 -> JSON (not HTML)
        not_found = self.client.get("/api/does-not-exist")
        self.assertEqual(not_found.status_code, 404)
        self.assertEqual(not_found.get_json()["status"], "Error")

        # 2. Live screen rejects non-string frame and invalid threshold
        bad_frame = self.client.post("/api/live/screen", json={"frame": 12345})
        self.assertEqual(bad_frame.status_code, 400)
        bad_live_thresh = self.client.post(
            "/api/live/screen",
            json={"frame": "abc", "threshold": "not-a-number"},
        )
        self.assertEqual(bad_live_thresh.status_code, 400)

        # 3. Negative limit clamped cleanly on /api/history
        hist_resp = self.client.get("/api/history?limit=-5&offset=-2")
        self.assertEqual(hist_resp.status_code, 200)

        # 5. Threshold 0.0 is preserved and CSV formula prefix is neutralized
        from database.db import record_prediction
        record_prediction(
            module_type="single_mad",
            verdict="Non-Match (Likely Different Persons)",
            filename="=CMD('calc').jpg",
            threshold_used=0.0,
        )
        rows = get_history(limit=1)
        self.assertEqual(rows[0]["threshold_used"], 0.0)
        csv_text = self.client.get("/api/export-csv").data.decode("utf-8")
        self.assertIn("'=CMD('calc').jpg", csv_text)

        # 6. Dashboard renders Non-Match with danger badge, not safe badge
        dash = self.client.get("/dashboard").data.decode("utf-8")
        self.assertIn("badge-danger\">Non-Match", dash)


if __name__ == "__main__":
    unittest.main()
