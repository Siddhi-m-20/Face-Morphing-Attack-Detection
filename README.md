# Face Morphing Attack Detection (S-MAD)

**Student:** Siddhi Manjarekar (Roll No. 25112020)  
**Course:** MCA Project — Single-Image Morphing Attack Detection (S-MAD)

This project detects whether a single facial image is **Bona fide (real)** or **Morphed (attack)** using PyTorch and a local Flask web application.

---

## What This Project Includes

- **Training Notebook (`mad_40k_3morph_no_blend.ipynb`):** Trains a **ConvNeXt-Tiny** model on Kaggle GPU using the SSMD dataset under a real-world imbalanced setup (`40,000` bona fide + `3` morphed images).
- **Code Documentation (`Code_pdf.pdf`):** Printable PDF of the project code.
- **Web Application (`app.py`):** Flask app to upload a face photo, view the prediction (`Bona fide` / `Morphed`), see the Grad-CAM heatmap, test live webcam screening, and check scan history in the dashboard.

---

## Dataset Setup (Zero ID Overlap)

All images are `256 x 256` RGB `.png` files from the **SSMD** dataset:

- **Train:** `40,000` Bona fide + `3` real Morphed images (simulates real-world traffic where genuine faces heavily outnumber morph attacks).
- **Validation:** `5,000` Bona fide + `2,000` Morphed images (used to select the best epoch and EER decision threshold).
- **Sealed Test:** `4,998` Bona fide + `15,000` Morphed images (untouched during training).
- **No Data Leakage:** Face IDs (`imgXXXXXX`) extracted from filenames are checked with `assert` so Train, Validation, and Test share **0 overlapping IDs**.

---

## Model & Training Approach

1. **Preprocessing vs. Data Augmentation:**
   - **Preprocessing** (applied to Train, Val, and Test): Resize to `256 x 256`, convert to PyTorch tensor, and normalize with ImageNet mean/std.
   - **Data Augmentation** (applied only during Train): Random crop, horizontal flip, small rotation, color jitter, and real-world photo degradations (random JPEG compression quality `55–95` in memory, downscale/upscale resize, mild Gaussian blur, and slight camera noise).
2. **SelfMAD Self-Supervised Blending:**
   - Uses `Image.blend` on pairs of bona fide faces during training (`make_blended_morph`) so the model learns blending cues alongside the real morphs.
3. **Model Architecture (`ConvNeXt-Tiny`):**
   - Uses pretrained **ConvNeXt-Tiny** (`torchvision.models.convnext_tiny`) with residual skip connections, `LayerNorm`, `7 x 7` depthwise convolutions, and `GELU` activation.
   - Replaces the final classifier layer with a 2-class head: `Linear(768 -> 512) -> GELU -> Dropout(0.4) -> Linear(512 -> 2)`.
4. **Two-Stage Training Loop:**
   - Stage 1 (`Epochs 1–2`): Freeze backbone and train only the new classifier head (`lr = 1e-3`).
   - Stage 2 (`Epochs 3–4`): Unfreeze all layers and fine-tune gently (`lr = 5e-5`, `AdamW`, Cosine Annealing LR, `CrossEntropyLoss` with capped class weights `max = 5.0` to avoid class collapse).
   - Follows standard PyTorch training steps: `optimizer.zero_grad()` -> forward prediction -> loss -> `loss.backward()` -> `optimizer.step()`.

---

## How Accuracy & Metrics Are Calculated

All metrics are computed manually from the **Confusion Matrix** `[[TN, FP], [FN, TP]]` (where class `0` = Bona fide and class `1` = Morphed):

- **TN (True Negative):** Real face correctly predicted as Real
- **FP (False Positive):** Real face wrongly predicted as Morphed
- **FN (False Negative):** Morphed face wrongly predicted as Real
- **TP (True Positive):** Morphed face correctly predicted as Morphed

Formulas used in the notebook:
- **Accuracy** = `(TP + TN) / (TN + FP + FN + TP)`
- **Precision** = `TP / (TP + FP)`
- **Recall** = `TP / (TP + FN)`
- **F1-Score** = `2 * Precision * Recall / (Precision + Recall)`
- **APCER** (missed morph attacks) = `FN / (TP + FN)`
- **BPCER** (real faces wrongly rejected) = `FP / (TN + FP)`
- **ACER** = `(APCER + BPCER) / 2`
- **EER** = Error rate at the threshold where `APCER = BPCER`
- **ROC-AUC** = Area under the ROC curve across all thresholds

Because the training set is heavily imbalanced (`40,000 : 3`), **Accuracy alone can be misleading** (for example, predicting every image as Real gives `99.99%` train accuracy while missing all attacks). Therefore, the notebook prints the **Confusion Matrix, Accuracy, Precision, Recall, F1, APCER, BPCER, EER, and ROC-AUC** for Train, Validation, and Sealed Test, and verifies that printed accuracy matches `(TP + TN) / Total`.

---

## Main Files

- `mad_40k_3morph_no_blend.ipynb` — Kaggle training & evaluation notebook
- `weights_40k_3m_noblend.pth` — Saved ConvNeXt-Tiny checkpoint (`eer_threshold = 20.53%`)
- `Code_pdf.pdf` — Project code PDF
- `app.py` — Flask web application entry point
- `config.py` — Model path, threshold, upload, and database settings
- `routes/` — Flask routes for Single MAD (`/`), Live Screening (`/live`), and Dashboard (`/dashboard`)
- `services/` — Model loading (`ConvNeXt-Tiny` / `ResNet-50` / `EfficientNet-B7`), face alignment, Grad-CAM, and biometric metrics
- `database/` — SQLite scan history database helper
- `templates/` and `static/` — Web UI pages, CSS, and JavaScript
- `demo_test_images/` — 12 unseen test images (`6` bona fide and `6` morphed) for quick demo testing
- `tests/` — Automated unit and route tests (`18` tests)

---

## How to Run Locally (Windows PowerShell)

1. **Install dependencies** (if setting up fresh):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Start the Flask web app:**
   ```powershell
   .\.venv\Scripts\python.exe app.py
   ```
   Open `http://127.0.0.1:5000` in your browser and upload any image from `demo_test_images/`.

3. **Run unit tests:**
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
