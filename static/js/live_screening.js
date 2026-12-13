/**
 * Live Webcam Screening Controller.
 * Captures frames at a throttled rate (2-3 FPS), sends them to the server for face detection
 * and MAD inference, and renders real-time telemetry and bounding boxes.
 */

document.addEventListener("DOMContentLoaded", () => {
    const video = document.getElementById("webcam");
    const overlayCanvas = document.getElementById("overlay-canvas");
    const placeholder = document.getElementById("video-placeholder");
    const btnToggle = document.getElementById("btn-toggle-cam");
    const btnCamText = document.getElementById("btn-cam-text");
    const camStatusMsg = document.getElementById("cam-status-msg");

    // Telemetry DOM elements
    const statusPill = document.getElementById("live-status-pill");
    const bonafideVal = document.getElementById("live-bonafide-val");
    const bonafideBar = document.getElementById("live-bonafide-bar");
    const morphedVal = document.getElementById("live-morphed-val");
    const morphedBar = document.getElementById("live-morphed-bar");
    const faceCountEl = document.getElementById("live-face-count");
    const latencyEl = document.getElementById("live-latency");
    const sharpnessEl = document.getElementById("live-sharpness");
    const brightnessEl = document.getElementById("live-brightness");
    const feedbackBox = document.getElementById("live-feedback-box");

    let isStreaming = false;
    let stream = null;
    let captureInterval = null;
    let isProcessing = false;

    // Offscreen canvas for grabbing frame JPEG
    const grabCanvas = document.createElement("canvas");
    const grabCtx = grabCanvas.getContext("2d");

    btnToggle.addEventListener("click", () => {
        if (!isStreaming) {
            startCamera();
        } else {
            stopCamera();
        }
    });

    async function startCamera() {
        camStatusMsg.textContent = "Requesting camera permissions...";
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: "user"
                },
                audio: false
            });

            video.setAttribute('playsinline', '');
            video.srcObject = stream;
            await video.play();

            isStreaming = true;
            placeholder.style.display = "none";
            btnToggle.classList.add("btn-live-stop");
            btnCamText.textContent = "Stop Camera";
            camStatusMsg.textContent = "Camera active. Controlled screening stream engaged.";

            // Resize canvas to match video and preserve native aspect ratio
            const vw = video.videoWidth || 640;
            const vh = video.videoHeight || 480;
            overlayCanvas.width = vw;
            overlayCanvas.height = vh;
            const targetWidth = Math.min(640, vw);
            grabCanvas.width = targetWidth;
            grabCanvas.height = Math.max(1, Math.round(targetWidth * (vh / vw)));

            // Start processing cycle: 2 FPS (every 500 ms)
            captureInterval = setInterval(captureAndScreenFrame, 500);
        } catch (err) {
            console.error("Camera access error:", err);
            camStatusMsg.textContent = "Camera access denied or unavailable: " + err.message;
            camStatusMsg.style.color = "#f87171";
        }
    }

    function stopCamera() {
        if (captureInterval) {
            clearInterval(captureInterval);
            captureInterval = null;
        }

        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            stream = null;
        }

        video.srcObject = null;
        isStreaming = false;
        placeholder.style.display = "flex";
        btnToggle.classList.remove("btn-live-stop");
        btnCamText.textContent = "Start Camera";
        camStatusMsg.textContent = "Camera stopped.";

        // Clear canvas
        const ctx = overlayCanvas.getContext("2d");
        ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

        // Reset telemetry
        statusPill.className = "status-badge-live status-live-idle";
        statusPill.textContent = "IDLE";
        bonafideVal.textContent = "0.0%";
        bonafideBar.style.width = "0%";
        morphedVal.textContent = "0.0%";
        morphedBar.style.width = "0%";
        faceCountEl.textContent = "0";
        latencyEl.textContent = "0 ms";
        feedbackBox.textContent = "Screening idle. Press 'Start Camera' to resume.";
    }

    async function captureAndScreenFrame() {
        if (!isStreaming || isProcessing || !video.videoWidth) return;

        isProcessing = true;
        try {
            grabCtx.drawImage(video, 0, 0, grabCanvas.width, grabCanvas.height);
            const frameBase64 = grabCanvas.toDataURL("image/jpeg", 0.95);

            const response = await fetch("/api/live/screen", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ frame: frameBase64 })
            });

            if (!response.ok) {
                throw new Error("Server responded with status " + response.status);
            }

            const data = await response.json();
            updateTelemetry(data);
        } catch (err) {
            console.warn("Screening frame request failed:", err);
            feedbackBox.textContent = "Telemetry sync issue: " + err.message;
        } finally {
            isProcessing = false;
        }
    }

    function updateTelemetry(data) {
        if (!data || !data.success) {
            feedbackBox.textContent = data.message || "Error processing frame.";
            return;
        }

        const ctx = overlayCanvas.getContext("2d");
        ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

        latencyEl.textContent = `${data.processing_time_ms || 0} ms`;
        faceCountEl.textContent = data.face_count || 0;

        if (data.quality) {
            sharpnessEl.textContent = data.quality.sharpness || "—";
            brightnessEl.textContent = data.quality.brightness || "—";
        }

        // Draw Bounding Box
        if (data.bbox) {
            // Scale bbox from grabCanvas (480x360) back to overlayCanvas
            const scaleX = overlayCanvas.width / grabCanvas.width;
            const scaleY = overlayCanvas.height / grabCanvas.height;

            const bx = data.bbox.x * scaleX;
            const by = data.bbox.y * scaleY;
            const bw = data.bbox.w * scaleX;
            const bh = data.bbox.h * scaleY;

            ctx.lineWidth = 3;
            if (data.label === "Bona fide") {
                ctx.strokeStyle = "#34d399";
                ctx.fillStyle = "rgba(52, 211, 153, 0.2)";
            } else if (data.label === "Morphed") {
                ctx.strokeStyle = "#f87171";
                ctx.fillStyle = "rgba(248, 113, 113, 0.2)";
            } else {
                ctx.strokeStyle = "#38bdf8";
                ctx.fillStyle = "rgba(56, 189, 248, 0.15)";
            }

            ctx.strokeRect(bx, by, bw, bh);
            ctx.fillRect(bx, by, bw, bh);

            // Label tag above bbox
            if (data.label) {
                ctx.font = "bold 14px Inter, sans-serif";
                ctx.fillStyle = data.label === "Bona fide" ? "#34d399" : "#f87171";
                ctx.fillText(`${data.label} (${data.confidence}%)`, bx, Math.max(20, by - 8));
            }
        }

        // Update probability bars and verdict
        if (data.face_detected && data.bonafide_prob !== undefined) {
            bonafideVal.textContent = `${data.bonafide_prob.toFixed(1)}%`;
            bonafideBar.style.width = `${data.bonafide_prob}%`;
            morphedVal.textContent = `${data.morphed_prob.toFixed(1)}%`;
            morphedBar.style.width = `${data.morphed_prob}%`;

            if (data.label === "Bona fide") {
                statusPill.className = "status-badge-live status-live-safe";
                statusPill.textContent = "BONA FIDE";
                feedbackBox.textContent = "Live frame classified as Bona Fide (genuine). Quality verified.";
            } else {
                statusPill.className = "status-badge-live status-live-danger";
                statusPill.textContent = "SUSPECTED MORPH";
                feedbackBox.textContent = "Attention: Morphed probability exceeded threshold. Potential morphing artifacts.";
            }
        } else {
            statusPill.className = "status-badge-live status-live-scanning";
            statusPill.textContent = data.status === "no_face" ? "NO FACE" : "MULTIPLE FACES";
            feedbackBox.textContent = data.message;
        }
    }
});
