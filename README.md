# Explainable Face Morphing Attack Detection (S-MAD)

An explainable **Single-Image Morphing Attack Detection (S-MAD)** web application and PyTorch training/evaluation pipeline built with **PyTorch**, **OpenCV**, **Flask**, and **SQLite** — designed for real-world image robustness and **ISO/IEC 30107-3** biometric benchmarking.

---

## Quick Start

Open PowerShell in `Morph_Detection_Project` and run:

```powershell
& ".\.venv\Scripts\python.exe" app.py
```

Wait until you see `Running on http://127.0.0.1:5000`, then open `http://127.0.0.1:5000` in your browser. Press **Ctrl+C** to stop the server.

### Run Automated Tests

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v
```

### Run ISO/IEC 30107-3 CLI Evaluation

```powershell
& ".\.venv\Scripts\python.exe" tools/evaluate_mad.py --max-per-class 100 --output-dir eval_report
```

---

## Clean Project Structure

```text
Morph_Detection_Project/
├── app.py                                     # Flask application factory & server entry point
├── config.py                                  # Centralized model, threshold, upload & DB settings
├── weights_40k_3m_noblend.pth                 # Trained ConvNeXt-Tiny S-MAD checkpoint (40k BF + 3 Morph)
├── requirements.txt                           # Verified Python dependencies
├── mad_40k_3morph_no_blend.ipynb              # Kaggle GPU training notebook (ConvNeXt-Tiny, 40k BF + 3 Morph)
├── README.md                                  # Setup, architecture & evaluation overview
├── demo_test_images/                          # 12 verified unseen test images (bonafide/ & morphed/)
│
├── routes/                                    # Flask Blueprints (HTTP controllers)
│   ├── mad_routes.py                          # GET/POST /, POST /api/analyze, GET /api/model-info
│   ├── live_routes.py                         # GET /live, POST /api/live/screen
│   └── dashboard_routes.py                    # GET /dashboard, /api/history, /api/stats, /api/export-csv
│
├── services/                                  # Core ML, vision & biometric services
│   ├── mad_service.py                         # Singleton MAD loader, calibrated threshold, softmax, Grad-CAM
│   ├── model_architectures.py                 # ConvNeXt-Tiny, ResNet-50 & EfficientNet-B7 architecture factory
│   ├── face_detection.py                      # OpenCV Haar face + eye localization & affine alignment
│   ├── metrics.py                             # ISO/IEC 30107-3 metrics (APCER, BPCER, ACER, EER, ROC-AUC)
│   └── live_screening.py                      # In-memory webcam frame screening (no disk storage)
│
├── database/                                  # Local audit logging
│   ├── db.py                                  # SQLite schema, stats queries & formula-safe CSV export
│   └── mad_history.db                         # Local scan metadata database
│
├── templates/ & static/                       # Responsive web UI (Jinja2 + CSS + JS)
├── tools/evaluate_mad.py                      # Offline benchmark CLI (APCER/BPCER/EER/ROC/DET/Grad-CAM)
└── tests/                                     # 18 unit & integration tests
```

---

## Core Modules

1. **Single-Image MAD (`/`, `POST /api/analyze`, `GET /api/model-info`)**:
   - Validates uploads (JPG/PNG/WEBP, ≤10 MB, structural check, EXIF transpose, RGB conversion).
   - Performs OpenCV Haar face + eye-coordinate alignment (losslessly preserving tightly cropped upright portraits while correcting tilted/uncropped photos).
   - Runs fine-tuned **ConvNeXt-Tiny** (`weights_40k_3m_noblend.pth`, auto-detected via `model_architectures.py`; also supports ResNet-50 and EfficientNet-B7 checkpoints).
   - Returns verdict (`Bona fide` / `Morphed`), `morph_detected` (`YES`/`NO`), `anomaly_score`, probability breakdown, aligned face preview, and **Grad-CAM** attention overlay.
2. **Live Screening (`/live`, `POST /api/live/screen`)**:
   - Samples webcam frames at ~2 FPS in RAM (never writes raw images to disk), detects faces, and runs frame-level MAD screening.
3. **Audit Dashboard (`/dashboard`, `/api/history`, `/api/stats`, `/api/export-csv`)**:
   - Displays scan KPIs, filterable history table, and formula-injection-safe CSV export.

---

## Trained Model & Unseen Demo Set

The active [`weights_40k_3m_noblend.pth`](weights_40k_3m_noblend.pth) (`ConvNeXt-Tiny`, calibrated `eer_threshold = 20.53%`) was trained on a Kaggle Tesla T4 GPU using [`mad_40k_3morph_no_blend.ipynb`](mad_40k_3morph_no_blend.ipynb):

- **Real-world extreme-imbalance training split:** `40,000` Bona fide + `3` real Morphed images (`0` overlapping face IDs across Train, Validation `5,000 + 2,000`, and Sealed Test `4,998 + 15,000`).
- **SelfMAD self-supervised face blending + real-world degradation augmentations** (JPEG Q55–95, Gaussian blur, sensor noise, downscale-upscale resampling, crop/rotation/lighting jitter).
- **Manual ISO/IEC 30107-3 & Classification Metrics:** Computes Confusion Matrix (`TN, FP, FN, TP`), exact `Accuracy = (TP + TN) / Total`, `Precision`, `Recall`, `F1-Score`, `APCER`, `BPCER`, `ACER`, `EER`, and `ROC-AUC`.
- **Verified Unseen Test Samples:** Includes 12 zero-leakage test images in [`demo_test_images/`](demo_test_images/README.txt) (`bonafide/` and `morphed/`) for reproducible local verification at `http://127.0.0.1:5000/`.
