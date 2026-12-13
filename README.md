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
├── weights.pth                                # Trained ResNet-50 S-MAD checkpoint (94 MB, <100 MB budget)
├── requirements.txt                           # Verified Python dependencies
├── train_mad_model_kaggle.ipynb               # Kaggle GPU training notebook (unseen-image generalization)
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
│   ├── model_architectures.py                 # ResNet-50 & EfficientNet-B7 architecture factory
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
   - Runs fine-tuned **ResNet-50** (`weights.pth`, 94 MB — within the <100 MB real-time deployment target; also supports EfficientNet-B7 checkpoints).
   - Returns verdict (`Bona fide` / `Morphed`), `morph_detected` (`YES`/`NO`), `anomaly_score`, probability breakdown, aligned face preview, and **Grad-CAM** attention overlay.
2. **Live Screening (`/live`, `POST /api/live/screen`)**:
   - Samples webcam frames at ~2 FPS in RAM (never writes raw images to disk), detects faces, and runs frame-level MAD screening.
3. **Audit Dashboard (`/dashboard`, `/api/history`, `/api/stats`, `/api/export-csv`)**:
   - Displays scan KPIs, filterable history table, and formula-injection-safe CSV export.

---

## Trained Model Results & Unseen Demo Set

The active [`weights.pth`](weights.pth) (`93.99 MB`, calibrated `eer_threshold = 9.79%`) was trained on a Kaggle Tesla T4 GPU using [`train_mad_model_kaggle.ipynb`](train_mad_model_kaggle.ipynb):

- **Contributor-disjoint ID-partitioned Train/Val split** (`28,857` Train / `4,913` Val, zero shared face IDs; `40,000` held-out test images kept sealed).
- **Real-world degradation augmentations** (JPEG Q55–95, Gaussian blur, sensor noise, downscale-upscale resampling, crop/rotation/lighting jitter) + **15% soft oval-mask face blends**.
- **Sealed 40,000-Image ISO/IEC 30107-3 Test Results:** `97.88%` Accuracy · `0.9960` ROC-AUC · `2.39%` EER · `2.88%` APCER · `1.67%` BPCER · `0.42%` BPCER@APCER=5%.
- **Real-World Perturbation Stress-Test:** `0.0%` false alarms (`BPCER`) across Clean PNG, JPEG Q75, Blur `r=1.2`, and Resize `128→256`, plus `95.0%` accuracy (`2.0%` EER) on unseen alpha-blended morphs.
- **Verified Unseen Test Samples:** Includes 12 zero-leakage test images in [`demo_test_images/`](demo_test_images/README.txt) (`bonafide/` and `morphed/`) for reproducible local verification at `http://127.0.0.1:5000/`.
