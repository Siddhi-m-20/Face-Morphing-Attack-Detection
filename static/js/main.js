/**
 * Morph Detection — Frontend Interaction and Validation
 */

document.addEventListener('DOMContentLoaded', () => {
    const uploadArea = document.getElementById('upload-area');
    const fileInput = document.getElementById('image-input');
    const fileNameEl = document.getElementById('file-name');
    const fileSizeEl = document.getElementById('file-size');
    const fileTypeEl = document.getElementById('file-type');
    const previewImg = document.getElementById('client-preview-img');
    const removeBtn = document.getElementById('remove-btn');
    const validationEl = document.getElementById('upload-validation');
    const validationText = document.getElementById('upload-validation-text');
    const uploadForm = document.getElementById('upload-form');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = document.getElementById('btn-text');

    // Initialize dynamic probability bars from data-percent
    document.querySelectorAll('.prob-bar-fill[data-percent]').forEach((el) => {
        const pct = el.getAttribute('data-percent');
        if (pct) {
            el.style.width = pct + '%';
        }
    });

    if (!uploadArea || !fileInput || !uploadForm) {
        return;
    }

    const MAX_SIZE = 10 * 1024 * 1024; // 10 MB
    const ALLOWED_EXTS = ['jpg', 'jpeg', 'png', 'webp'];

    /* ── Utilities ─────────────────────────────────── */
    function formatFileSize(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
        return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
    }

    function getExtension(name) {
        const parts = name.split('.');
        return parts.length > 1 ? parts.pop().toLowerCase() : '';
    }

    function showValidation(msg) {
        if (!validationText || !validationEl) return;
        validationText.textContent = msg;
        validationEl.classList.add('visible', 'validation-error');
    }

    function hideValidation() {
        if (!validationText || !validationEl) return;
        validationEl.classList.remove('visible', 'validation-error');
        validationText.textContent = '';
    }

    /* ── Drag & Drop ───────────────────────────────── */
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        uploadArea.addEventListener(eventName, preventDefaults, false);
        document.body.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        uploadArea.addEventListener(eventName, () => {
            if (!uploadArea.classList.contains('has-file')) {
                uploadArea.classList.add('drag-over');
            }
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        uploadArea.addEventListener(eventName, () => uploadArea.classList.remove('drag-over'), false);
    });

    uploadArea.addEventListener('drop', handleDrop, false);

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files && files.length > 0) {
            fileInput.files = files;
            handleFileSelect(fileInput);
        }
    }

    /* ── File Validation & Selection ────────────────── */
    function validateFile(file) {
        const ext = getExtension(file.name);
        if (!ALLOWED_EXTS.includes(ext)) {
            return 'Unsupported format ".' + ext + '". Please upload JPG, JPEG, PNG, or WEBP.';
        }
        if (file.size > MAX_SIZE) {
            return 'File is too large (' + formatFileSize(file.size) + '). Maximum allowed size is 10 MB.';
        }
        return null;
    }

    function handleFileSelect(input) {
        hideValidation();

        if (!input.files || !input.files[0]) {
            clearSelection();
            return;
        }

        const file = input.files[0];
        const error = validateFile(file);

        if (error) {
            showValidation(error);
            clearSelection();
            return;
        }

        // Populate file info
        if (fileNameEl) fileNameEl.textContent = file.name;
        if (fileSizeEl) fileSizeEl.textContent = formatFileSize(file.size);
        if (fileTypeEl) fileTypeEl.textContent = file.type || ('image/' + getExtension(file.name));

        // Generate preview
        const reader = new FileReader();
        reader.onload = function (e) {
            if (previewImg) previewImg.src = e.target.result;
            uploadArea.classList.add('has-file');
        };
        reader.readAsDataURL(file);
    }

    fileInput.addEventListener('change', function () {
        handleFileSelect(this);
    });

    /* ── Remove File ───────────────────────────────── */
    function clearSelection() {
        fileInput.value = '';
        uploadArea.classList.remove('has-file');
        if (previewImg) previewImg.src = '';
        if (fileNameEl) fileNameEl.textContent = '';
        if (fileSizeEl) fileSizeEl.textContent = '';
        if (fileTypeEl) fileTypeEl.textContent = '';
    }

    if (removeBtn) {
        removeBtn.addEventListener('click', function (e) {
            e.preventDefault();
            e.stopPropagation();
            hideValidation();
            clearSelection();
        });
    }

    /* ── Submit Guard & Loading State ───────────────── */
    const loadingOverlay = document.getElementById('loading-overlay');
    const stepPreprocess = document.getElementById('step-preprocess');
    const stepInference = document.getElementById('step-inference');
    const stepResult = document.getElementById('step-result');

    function activateStep(stepEl) {
        if (!stepEl) return;
        stepEl.classList.add('active');
        const icon = stepEl.querySelector('.step-icon');
        if (icon) icon.innerHTML = '<span class="step-spinner"></span>';
    }

    function completeStep(stepEl) {
        if (!stepEl) return;
        stepEl.classList.remove('active');
        stepEl.classList.add('done');
        const icon = stepEl.querySelector('.step-icon');
        if (icon) icon.innerHTML = '✓';
    }

    uploadForm.addEventListener('submit', function (e) {
        if (!fileInput.files || !fileInput.files[0]) {
            e.preventDefault();
            showValidation('Please select an image before analyzing.');
            return;
        }

        const error = validateFile(fileInput.files[0]);
        if (error) {
            e.preventDefault();
            showValidation(error);
            return;
        }

        if (submitBtn) submitBtn.disabled = true;
        if (btnText) btnText.innerHTML = '<span class="spinner"></span> Analyzing…';

        // Show loading overlay with staged steps
        if (loadingOverlay) loadingOverlay.classList.add('visible');

        activateStep(stepPreprocess);

        setTimeout(function () {
            completeStep(stepPreprocess);
            activateStep(stepInference);
        }, 400);

        setTimeout(function () {
            completeStep(stepInference);
            activateStep(stepResult);
        }, 900);
    });
});
