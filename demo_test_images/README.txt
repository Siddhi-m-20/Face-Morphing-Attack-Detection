DEMO & VERIFICATION TEST IMAGES (ZERO TRAIN/VAL OVERLAP)
========================================================
Active Model: ConvNeXt-Tiny (weights_40k_3m_noblend.pth) | Calibrated Threshold: 20.53%

All 12 curated images below come strictly from unseen evaluation data
(zero overlapping face IDs with the training pool):

bonafide/
  01_real_clean_portrait.png        - Clean unseen genuine portrait (PNG)
  02_real_clean_portrait_2.png      - Clean unseen genuine portrait #2 (PNG)
  03_real_phone_jpeg_q75.jpg        - Phone/WhatsApp JPEG Q75 compressed real face
  04_real_web_jpeg_q85.jpg          - Standard web JPEG Q85 real face
  05_real_passport_tilted.jpg       - Uncropped tilted (+6 deg) passport-style real face
  06_real_soft_webcam.jpg           - Slightly resized & soft webcam-style real face

morphed/
  01_morph_ssmd_clean.png           - Clean unseen SSMD morphed portrait (PNG)
  02_morph_ssmd_clean_2.png         - Clean unseen SSMD morphed portrait #2 (PNG)
  03_morph_ssmd_jpeg_q75.jpg        - JPEG Q75 recompressed morphed attack
  04_morph_ssmd_resized.jpg         - Downscale-upscale resized morphed attack
  05_morph_alpha_blend_new.jpg      - 50/50 full alpha-blend of 2 unseen eval faces
  06_morph_soft_oval_new.jpg        - Soft oval-mask blend of 2 unseen eval faces

Usage: Upload any image from bonafide/ or morphed/ at http://127.0.0.1:5000/
