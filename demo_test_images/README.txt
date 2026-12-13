DEMO & VERIFICATION TEST IMAGES (ZERO TRAIN/VAL OVERLAP)
========================================================
Active Model: ResNet-50 (weights.pth) | Calibrated Threshold: 9.79%
All 12 images below come strictly from SSMD's held-out evaluation split
(os25k_bf_e & m15k_e) and were verified to share ZERO face IDs with the
training or validation pool (os25k_bf_t & m15k_t).

File                                       | Ground Truth | Model Output | BF %   | MP %   | Description
-----------------------------------------------------------------------------------------------------------------------------
bonafide/01_real_clean_portrait.png        | Bona fide  | Bona fide  |  90.6% |   9.4% | Clean unseen genuine portrait (PNG)
bonafide/02_real_clean_portrait_2.png      | Bona fide  | Bona fide  |  93.1% |   6.9% | Clean unseen genuine portrait #2 (PNG)
bonafide/03_real_phone_jpeg_q75.jpg        | Bona fide  | Bona fide  |  95.3% |   4.7% | Phone/WhatsApp JPEG Q75 compressed real face
bonafide/04_real_web_jpeg_q85.jpg          | Bona fide  | Bona fide  |  91.9% |   8.1% | Standard web JPEG Q85 real face
bonafide/05_real_passport_tilted.jpg       | Bona fide  | Bona fide  |  93.6% |   6.4% | Uncropped tilted (+6 deg) passport-style real face
bonafide/06_real_soft_webcam.jpg           | Bona fide  | Bona fide  |  93.8% |   6.2% | Slightly resized & soft webcam-style real face
morphed/01_morph_ssmd_clean.png            | Morphed    | Morphed    |  44.1% |  55.9% | Clean unseen SSMD morphed portrait (PNG)
morphed/02_morph_ssmd_clean_2.png          | Morphed    | Morphed    |  73.3% |  26.7% | Clean unseen SSMD morphed portrait #2 (PNG)
morphed/03_morph_ssmd_jpeg_q75.jpg         | Morphed    | Morphed    |  16.2% |  83.8% | JPEG Q75 recompressed morphed attack
morphed/04_morph_ssmd_resized.jpg          | Morphed    | Morphed    |  21.8% |  78.2% | Downscale-upscale resized morphed attack
morphed/05_morph_alpha_blend_new.jpg       | Morphed    | Morphed    |   0.7% |  99.3% | Brand-new 50/50 full alpha-blend of 2 unseen eval faces
morphed/06_morph_soft_oval_new.jpg         | Morphed    | Morphed    |   2.3% |  97.7% | Brand-new soft oval-mask blend of 2 unseen eval faces

Tip for live demo: Upload any image from bonafide/ or morphed/ at http://127.0.0.1:5000/
