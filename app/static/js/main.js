/* FaceTrack Attendance System — Frontend Interactivity & Motion Choreography */

document.addEventListener("DOMContentLoaded", () => {
    initAutoDismissAlerts();
    initDeleteConfirmations();
    initCourseManagementModal();
    initStudentSearchFilter();
    initAuditLogFilter();
    initFileUploadDropZones();
    initWebcamCapture();
    initLiveAttendanceBurst();
    initFormValidation();
});

/**
 * Automatically dismiss flash alert banners after 6 seconds.
 */
function initAutoDismissAlerts() {
    const alerts = document.querySelectorAll(".auto-dismiss-alert");
    alerts.forEach((alertEl) => {
        setTimeout(() => {
            if (typeof bootstrap !== "undefined" && bootstrap.Alert) {
                const instance = bootstrap.Alert.getOrCreateInstance(alertEl);
                instance.close();
            } else {
                alertEl.remove();
            }
        }, 6000);
    });
}

/**
 * Attach Bootstrap modal confirmation to student deletion buttons & live table filter.
 */
function initDeleteConfirmations() {
    const modalEl = document.getElementById("deleteStudentModal");
    const modalNameEl = document.getElementById("modalStudentName");
    const confirmForm = document.getElementById("confirmDeleteForm");
    const buttons = document.querySelectorAll(".open-delete-modal-btn");

    buttons.forEach((btn) => {
        btn.addEventListener("click", () => {
            const url = btn.getAttribute("data-delete-url");
            const studentName = btn.getAttribute("data-student-name") || "this student";
            if (modalEl && confirmForm && modalNameEl && typeof bootstrap !== "undefined") {
                const staleRoll = confirmForm.querySelector('input[name="roll_no"]');
                if (staleRoll) staleRoll.remove();
                modalNameEl.textContent = studentName;
                confirmForm.setAttribute("action", url);
                bootstrap.Modal.getOrCreateInstance(modalEl).show();
            }
        });
    });

    const rollForm = document.querySelector(".delete-by-roll-form");
    if (rollForm) {
        rollForm.addEventListener("submit", (event) => {
            const rollInput = document.getElementById("deleteRollInput");
            const rollVal = rollInput ? rollInput.value.trim() : "";
            if (!rollVal) {
                event.preventDefault();
                return;
            }
            if (modalEl && confirmForm && modalNameEl && typeof bootstrap !== "undefined") {
                event.preventDefault();
                modalNameEl.textContent = `Roll No ${rollVal}`;
                confirmForm.setAttribute("action", rollForm.getAttribute("action"));
                let hiddenRoll = confirmForm.querySelector('input[name="roll_no"]');
                if (!hiddenRoll) {
                    hiddenRoll = document.createElement("input");
                    hiddenRoll.type = "hidden";
                    hiddenRoll.name = "roll_no";
                    confirmForm.appendChild(hiddenRoll);
                }
                hiddenRoll.value = rollVal;
                bootstrap.Modal.getOrCreateInstance(modalEl).show();
            }
        });
    }
}

function initCourseManagementModal() {
    const modalEl = document.getElementById("editCoursesModal");
    const nameEl = document.getElementById("coursesModalStudentName");
    const formEl = document.getElementById("editCoursesForm");
    const buttons = document.querySelectorAll(".open-courses-modal-btn");
    if (!modalEl || !formEl || !buttons.length) return;

    buttons.forEach((btn) => {
        btn.addEventListener("click", () => {
            const url = btn.getAttribute("data-courses-url") || "";
            const studentName = btn.getAttribute("data-student-name") || "this student";
            let currentCourses = [];
            try {
                currentCourses = JSON.parse(btn.getAttribute("data-student-courses") || "[]");
            } catch (_) {
                currentCourses = [];
            }
            const normalizedSet = new Set(
                currentCourses.map((c) => String(c || "").trim().toLowerCase()).filter(Boolean)
            );

            if (nameEl) nameEl.textContent = studentName;
            formEl.setAttribute("action", url);
            formEl.querySelectorAll(".edit-course-checkbox").forEach((cb) => {
                cb.checked = normalizedSet.has(String(cb.value || "").trim().toLowerCase());
            });
            if (typeof bootstrap !== "undefined") {
                bootstrap.Modal.getOrCreateInstance(modalEl).show();
            }
        });
    });

    formEl.addEventListener("submit", (event) => {
        const checked = formEl.querySelectorAll(".edit-course-checkbox:checked");
        if (!checked.length) {
            event.preventDefault();
            window.alert("Please select at least one course for the student.");
        }
    });
}

function initStudentSearchFilter() {
    const searchInput = document.getElementById("studentSearchInput");
    const rows = document.querySelectorAll(".student-row");
    if (!searchInput || !rows.length) return;

    searchInput.addEventListener("input", () => {
        const q = searchInput.value.trim().toLowerCase();
        rows.forEach((row) => {
            const hay = row.getAttribute("data-search") || "";
            row.style.display = hay.includes(q) ? "" : "none";
        });
    });
}

function initAuditLogFilter() {
    const searchInput = document.getElementById("logSearchInput");
    const actionSelect = document.getElementById("logActionFilter");
    const countBadge = document.getElementById("auditLogCountBadge");
    const rows = document.querySelectorAll(".audit-log-row");
    if ((!searchInput && !actionSelect) || !rows.length) return;

    const applyFilters = () => {
        const q = searchInput ? searchInput.value.trim().toLowerCase() : "";
        const act = actionSelect ? actionSelect.value.trim() : "";
        let visible = 0;
        rows.forEach((row) => {
            const rowAction = row.getAttribute("data-action") || "";
            const hay = row.getAttribute("data-search") || "";
            const matchesAction = !act || rowAction === act;
            const matchesText = !q || hay.includes(q);
            const show = matchesAction && matchesText;
            row.style.display = show ? "" : "none";
            if (show) visible += 1;
        });
        if (countBadge) {
            countBadge.textContent = `${visible} Event(s)`;
        }
    };

    if (searchInput) searchInput.addEventListener("input", applyFilters);
    if (actionSelect) actionSelect.addEventListener("change", applyFilters);
}

/**
 * Handle file input image previews and drag-and-drop visual feedback.
 */
function initFileUploadDropZones() {
    const fileInputs = document.querySelectorAll(".image-file-input");

    fileInputs.forEach((input) => {
        const dropZone = input.closest(".upload-drop-zone");
        const previewSelector = input.getAttribute("data-preview-target");
        const previewGrid = previewSelector ? document.querySelector(previewSelector) : null;

        const renderFilePreviews = () => {
            if (!previewGrid) return;
            previewGrid.querySelectorAll(".preview-item[data-source='file']").forEach((el) => el.remove());

            const files = Array.from(input.files || []);
            files.forEach((file) => {
                if (!file.type.startsWith("image/")) return;
                const reader = new FileReader();
                reader.onload = (e) => {
                    const item = createPreviewCard(e.target.result, "File", "file");
                    previewGrid.appendChild(item);
                    updateEnrollCount();
                };
                reader.readAsDataURL(file);
            });
            updateEnrollCount();
        };

        input.addEventListener("change", renderFilePreviews);

        if (dropZone) {
            ["dragenter", "dragover"].forEach((evtName) => {
                dropZone.addEventListener(evtName, (e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    dropZone.classList.add("drag-over");
                });
            });

            ["dragleave", "drop"].forEach((evtName) => {
                dropZone.addEventListener(evtName, (e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    dropZone.classList.remove("drag-over");
                });
            });

            dropZone.addEventListener("drop", (e) => {
                const droppedFiles = e.dataTransfer ? e.dataTransfer.files : null;
                if (!droppedFiles || droppedFiles.length === 0) return;

                const dt = new DataTransfer();
                const isMultiple = input.hasAttribute("multiple");
                if (isMultiple && input.files) {
                    Array.from(input.files).forEach((f) => dt.items.add(f));
                }
                Array.from(droppedFiles).forEach((f, idx) => {
                    if (f.type.startsWith("image/") && (isMultiple || idx === 0)) {
                        dt.items.add(f);
                    }
                });
                input.files = dt.files;
                renderFilePreviews();
            });
        }
    });
}

/**
 * Wait briefly until the video element has decoded frame dimensions.
 */
async function waitForVideoFrame(video) {
    if (video.readyState >= 2 && video.videoWidth > 0) return;
    await new Promise((resolve) => {
        let settled = false;
        const finish = () => {
            if (settled) return;
            settled = true;
            video.removeEventListener("loadedmetadata", finish);
            video.removeEventListener("canplay", finish);
            resolve();
        };
        video.addEventListener("loadedmetadata", finish, { once: true });
        video.addEventListener("canplay", finish, { once: true });
        setTimeout(finish, 1500);
    });
}

/**
 * Draw a horizontally mirrored, size-capped video frame onto canvas and encode as JPEG data URL.
 */
function captureScaledFrame(video, canvas, maxDim, quality) {
    const srcW = video.videoWidth || 640;
    const srcH = video.videoHeight || 480;
    const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
    const width = Math.max(160, Math.round(srcW * scale));
    const height = Math.max(120, Math.round(srcH * scale));

    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, width, height);
    ctx.restore();
    return canvas.toDataURL("image/jpeg", quality);
}

/**
 * Update feedback text with subtle tone styling for live attendance actions.
 */
function setLiveFeedback(el, message, tone = "muted") {
    if (!el) return;
    const toneClass = {
        muted: "small text-muted mt-2",
        info: "alert alert-info py-2 px-3 small mt-2 mb-0",
        success: "alert alert-success py-2 px-3 small mt-2 mb-0",
        warning: "alert alert-warning py-2 px-3 small mt-2 mb-0",
        danger: "alert alert-danger py-2 px-3 small mt-2 mb-0",
    }[tone] || "small text-muted mt-2";
    el.className = toneClass;
    el.textContent = message;
}

/**
 * Summarize scan outcomes into concise banner copy and tone.
 */
function formatScanSummary(data) {
    const faces = data.faces || [];
    if (!data.success || !faces.length) {
        return { tone: "warning", text: data.error || "No faces detected in camera burst." };
    }
    const present = faces.filter((f) => f.status === "present");
    const dup = faces.filter((f) => f.status === "duplicate");
    const flagged = faces.filter((f) => f.status === "flagged");
    const notEnrolled = faces.filter((f) => f.status === "not_enrolled");
    const rejected = faces.filter((f) => f.status === "rejected");

    const parts = [];
    if (present.length) parts.push(`Marked Present: ${present.map((f) => f.name).join(", ")}`);
    if (dup.length) parts.push(`Already Marked Today: ${dup.map((f) => f.name).join(", ")}`);
    if (flagged.length) parts.push(`Flagged for Review: ${flagged.map((f) => f.name).join(", ")}`);
    if (notEnrolled.length) {
        parts.push(`Not Enrolled in ${data.course || "Course"}: ${notEnrolled.map((f) => f.name).join(", ")}`);
    }
    if (rejected.length) parts.push(`Unknown / Not Enrolled (${rejected.length})`);

    let tone = "success";
    if (notEnrolled.length && !present.length) tone = "danger";
    else if (flagged.length || rejected.length || notEnrolled.length) tone = "warning";
    else if (dup.length && !present.length) tone = "info";

    return {
        tone,
        text: `${parts.join(" • ")} (${Math.round(data.latency_ms || 0)} ms)`,
    };
}

/**
 * Refresh the Attendance Log card in-place without stopping the live webcam stream.
 */
async function refreshAttendanceLogCard() {
    const logCard = document.getElementById("attendanceLogCard");
    if (!logCard) return;
    try {
        const resp = await fetch(window.location.href, { cache: "no-store" });
        if (!resp.ok) return;
        const html = await resp.text();
        const doc = new DOMParser().parseFromString(html, "text/html");
        const freshCard = doc.getElementById("attendanceLogCard");
        if (freshCard) {
            logCard.innerHTML = freshCard.innerHTML;
        }
    } catch (_) {
        // Non-fatal: the Verification Result panel still displays the outcome.
    }
}

/**
 * Initialize webcam access, live preview, and base64 frame capture for enrollment.
 */
function initWebcamCapture() {
    const video = document.getElementById("webcamVideo");
    const canvas = document.getElementById("webcamCanvas");
    const thumbCanvas = document.getElementById("webcamThumbCanvas");
    const placeholder = document.getElementById("webcamPlaceholder");
    const statusBadge = document.getElementById("webcamStatusBadge");
    const startBtn = document.getElementById("startWebcamBtn");
    const captureBtn = document.getElementById("captureFrameBtn");
    const stopBtn = document.getElementById("stopWebcamBtn");
    const errorAlert = document.getElementById("webcamErrorAlert");
    const previewGrid = document.getElementById("enrollPreviewGrid");
    const capturedInputsContainer = document.getElementById("capturedInputsContainer");

    if (!video || !canvas || !startBtn || !captureBtn || !stopBtn) {
        return;
    }

    let mediaStream = null;
    let captureSequence = 0;

    const showWebcamError = (msg) => {
        if (!errorAlert) return;
        errorAlert.textContent = msg;
        errorAlert.classList.remove("d-none");
    };

    const clearWebcamError = () => {
        if (!errorAlert) return;
        errorAlert.textContent = "";
        errorAlert.classList.add("d-none");
    };

    const stopStream = () => {
        if (mediaStream) {
            mediaStream.getTracks().forEach((track) => track.stop());
            mediaStream = null;
        }
        video.srcObject = null;
        video.classList.add("d-none");
        if (placeholder) placeholder.classList.remove("d-none");
        captureBtn.disabled = true;
        stopBtn.disabled = true;
        startBtn.disabled = false;
        if (statusBadge) {
            statusBadge.textContent = "Camera Idle";
            statusBadge.style.borderColor = "";
            statusBadge.style.color = "";
        }
    };

    startBtn.addEventListener("click", async () => {
        clearWebcamError();
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            showWebcamError("Webcam API is unavailable here. Open this link in Chrome/Safari over HTTPS, or upload photos on the left.");
            return;
        }
        try {
            mediaStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
                audio: false,
            });
            video.srcObject = mediaStream;
            video.classList.remove("d-none");
            if (placeholder) placeholder.classList.add("d-none");
            await video.play();
            await waitForVideoFrame(video);
            captureBtn.disabled = false;
            stopBtn.disabled = false;
            startBtn.disabled = true;
            if (statusBadge) {
                statusBadge.textContent = "Camera Active";
                statusBadge.style.borderColor = "rgba(91, 200, 112, 0.5)";
                statusBadge.style.color = "#5bc870";
            }
        } catch (err) {
            showWebcamError(`Unable to access webcam (${err.message || "Permission denied"}). If using an embedded preview tab, open this URL in Chrome/Safari or upload photos on the left.`);
            stopStream();
        }
    });

    captureBtn.addEventListener("click", () => {
        if (!mediaStream || video.readyState < 2) {
            showWebcamError("Camera stream is not ready yet.");
            return;
        }
        clearWebcamError();

        const fullDataUrl = captureScaledFrame(video, canvas, 640, 0.82);

        let thumbDataUrl = fullDataUrl;
        if (thumbCanvas) {
            thumbCanvas.width = 160;
            thumbCanvas.height = 120;
            const tCtx = thumbCanvas.getContext("2d");
            tCtx.drawImage(canvas, 0, 0, 160, 120);
            thumbDataUrl = thumbCanvas.toDataURL("image/jpeg", 0.78);
        }

        captureSequence += 1;
        const captureId = `capture-${captureSequence}`;

        if (capturedInputsContainer) {
            const hiddenInput = document.createElement("input");
            hiddenInput.type = "hidden";
            hiddenInput.name = "captured_images";
            hiddenInput.value = fullDataUrl;
            hiddenInput.dataset.captureId = captureId;
            capturedInputsContainer.appendChild(hiddenInput);
        }

        if (previewGrid) {
            const card = createPreviewCard(thumbDataUrl, "Webcam", "webcam", () => {
                if (capturedInputsContainer) {
                    const targetInput = capturedInputsContainer.querySelector(
                        `input[data-capture-id="${captureId}"]`
                    );
                    if (targetInput) targetInput.remove();
                }
                card.remove();
                updateEnrollCount();
            });
            previewGrid.appendChild(card);
        }

        updateEnrollCount();
    });

    stopBtn.addEventListener("click", stopStream);
    window.addEventListener("beforeunload", stopStream);
}

/**
 * Initialize live multi-frame burst capture with scan-beam visual state indication.
 */
function initLiveAttendanceBurst() {
    const video = document.getElementById("liveAttVideo");
    const canvas = document.getElementById("liveAttCanvas");
    const webcamBox = document.getElementById("liveWebcamBox");
    const placeholder = document.getElementById("liveAttPlaceholder");
    const statusBadge = document.getElementById("liveCamStatusBadge");
    const startBtn = document.getElementById("startLiveCamBtn");
    const verifyBtn = document.getElementById("verifyLiveBurstBtn");
    const stopBtn = document.getElementById("stopLiveCamBtn");
    const feedback = document.getElementById("liveCamFeedback");

    if (!video || !canvas || !startBtn || !verifyBtn || !stopBtn) {
        return;
    }

    let stream = null;
    const defaultVerifyHtml = verifyBtn.innerHTML;

    const stopLive = () => {
        if (stream) {
            stream.getTracks().forEach((t) => t.stop());
            stream = null;
        }
        video.srcObject = null;
        video.classList.add("d-none");
        if (placeholder) placeholder.classList.remove("d-none");
        if (webcamBox) webcamBox.classList.remove("is-scanning");
        verifyBtn.disabled = true;
        verifyBtn.innerHTML = defaultVerifyHtml;
        stopBtn.disabled = true;
        startBtn.disabled = false;
        if (statusBadge) {
            statusBadge.textContent = "Camera Idle";
            statusBadge.style.borderColor = "";
            statusBadge.style.color = "";
        }
    };

    startBtn.addEventListener("click", async () => {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            setLiveFeedback(
                feedback,
                "Webcam API unavailable here. Open this URL in Chrome/Safari over HTTPS or localhost and allow camera permission.",
                "warning"
            );
            return;
        }
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
                audio: false,
            });
            video.srcObject = stream;
            video.classList.remove("d-none");
            if (placeholder) placeholder.classList.add("d-none");
            await video.play();
            await waitForVideoFrame(video);
            verifyBtn.disabled = false;
            stopBtn.disabled = false;
            startBtn.disabled = true;
            if (statusBadge) {
                statusBadge.textContent = "Live Ready";
                statusBadge.style.borderColor = "rgba(91, 200, 112, 0.5)";
                statusBadge.style.color = "#5bc870";
            }
            setLiveFeedback(feedback, "Camera ready. Click 'Scan & Verify (Blink)' and blink naturally.", "info");
        } catch (err) {
            setLiveFeedback(
                feedback,
                `Camera error (${err.message || "Permission denied"}). Open this link in Chrome/Safari and allow camera permissions.`,
                "danger"
            );
            stopLive();
        }
    });

    verifyBtn.addEventListener("click", async () => {
        if (!stream || video.readyState < 2) {
            setLiveFeedback(feedback, "Camera stream is not ready yet. Wait a second and try again.", "warning");
            return;
        }
        verifyBtn.disabled = true;
        verifyBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-1" role="status" aria-hidden="true"></span>Scanning...';
        if (webcamBox) webcamBox.classList.add("is-scanning");

        const frames = [];
        const totalFrames = 8;
        setLiveFeedback(feedback, "Capturing 8 frames (~1.0s) — please blink once now...", "info");

        for (let i = 0; i < totalFrames; i++) {
            const isPrimary = i === totalFrames - 1;
            frames.push(captureScaledFrame(video, canvas, isPrimary ? 640 : 360, isPrimary ? 0.82 : 0.58));
            setLiveFeedback(feedback, `Scanning (${i + 1}/${totalFrames}) — blink naturally...`, "info");
            if (i < totalFrames - 1) {
                await new Promise((r) => setTimeout(r, 140));
            }
        }

        verifyBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-1" role="status" aria-hidden="true"></span>Verifying...';
        setLiveFeedback(feedback, "Verifying identity & anti-spoofing liveness...", "info");

        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 45000);

        try {
            const course = document.getElementById("liveCourse")?.value || "";
            const strategy = document.getElementById("liveStrategy")?.value || "combined";
            const resp = await fetch("/api/attendance/live", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ course, liveness_strategy: strategy, frames }),
                signal: controller.signal,
            });
            const rawText = await resp.text();
            let data = null;
            try {
                data = JSON.parse(rawText);
            } catch (_) {
                throw new Error(`Server returned HTTP ${resp.status} (non-JSON response).`);
            }
            if (!resp.ok && (!data || data.success === undefined)) {
                throw new Error((data && data.error) || `Server returned HTTP ${resp.status}`);
            }

            renderLiveScanResult(data);
            const summary = formatScanSummary(data);
            setLiveFeedback(feedback, summary.text, summary.tone);
            if ((data.faces || []).some((f) => f.status === "present" || f.status === "flagged")) {
                await refreshAttendanceLogCard();
            }
        } catch (err) {
            const msg = err.name === "AbortError"
                ? "Verification timed out over the connection. Try again or switch to Texture Only mode."
                : `Request failed: ${err.message}`;
            setLiveFeedback(feedback, msg, "danger");
        } finally {
            clearTimeout(timeoutId);
            if (webcamBox) webcamBox.classList.remove("is-scanning");
            verifyBtn.innerHTML = defaultVerifyHtml;
            verifyBtn.disabled = !stream;
        }
    });

    stopBtn.addEventListener("click", stopLive);
    window.addEventListener("beforeunload", stopLive);
}

function renderLiveScanResult(data) {
    const panel = document.getElementById("scanResultPanel");
    const imgEl = document.getElementById("scanAnnotatedImg");
    const badgeEl = document.getElementById("scanLatencyBadge");
    const tbody = document.getElementById("scanFacesTableBody");
    if (!panel || !tbody) return;

    panel.classList.add("is-entering");
    panel.classList.remove("d-none");
    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            panel.classList.remove("is-entering");
        });
    });

    if (imgEl && data.annotated_image) imgEl.src = data.annotated_image;
    if (badgeEl) {
        badgeEl.textContent = `${data.faces_detected || 0} face(s) • ${Math.round(data.latency_ms || 0)} ms`;
    }

    tbody.innerHTML = "";
    (data.faces || []).forEach((face) => {
        let statusHtml = `<span class="status-badge badge-absent">Unknown Rejected</span>`;
        if (face.status === "present") {
            statusHtml = `<span class="status-badge badge-present">Present</span>`;
        } else if (face.status === "duplicate") {
            statusHtml = `<span class="status-badge badge-present">Already Marked</span>`;
        } else if (face.status === "flagged") {
            statusHtml = `<span class="status-badge badge-flagged">Flagged</span>`;
        } else if (face.status === "not_enrolled") {
            statusHtml = `<span class="status-badge badge-absent">Not Enrolled</span>`;
        }

        const texStr = face.texture_score !== null && face.texture_score !== undefined
            ? ` • tex: ${(face.texture_score * 100).toFixed(0)}%`
            : "";
        const blinkStr = face.blink_count !== null && face.blink_count !== undefined
            ? ` • blinks: ${face.blink_count}`
            : "";

        const row = document.createElement("tr");
        row.innerHTML = `
            <td class="tabular-nums">${face.face_index}</td>
            <td><div class="fw-semibold">${escapeHtml(face.name)}</div><small class="text-muted">${escapeHtml(face.roll_no)}</small></td>
            <td class="tabular-nums">${(face.confidence * 100).toFixed(1)}%</td>
            <td class="tabular-nums">${(face.liveness_score * 100).toFixed(1)}%<div class="small text-muted">${escapeHtml(face.liveness_method)}${texStr}${blinkStr}</div></td>
            <td>${statusHtml}<div class="small text-muted mt-1">${escapeHtml(face.notes)}</div></td>
        `;
        tbody.appendChild(row);
    });

    panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function escapeHtml(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

function createPreviewCard(src, label, sourceType, onRemove = null) {
    const wrapper = document.createElement("div");
    wrapper.className = "preview-item";
    wrapper.dataset.source = sourceType;

    const img = document.createElement("img");
    img.src = src;
    img.alt = `${label} preview`;
    wrapper.appendChild(img);

    const tag = document.createElement("span");
    tag.className = "preview-tag";
    tag.textContent = label;
    wrapper.appendChild(tag);

    if (typeof onRemove === "function") {
        const removeBtn = document.createElement("button");
        removeBtn.type = "button";
        removeBtn.className = "preview-remove-btn";
        removeBtn.title = "Remove captured image";
        removeBtn.innerHTML = "&times;";
        removeBtn.addEventListener("click", onRemove);
        wrapper.appendChild(removeBtn);
    }

    return wrapper;
}

function updateEnrollCount() {
    const countBadge = document.getElementById("enrollImageCount");
    if (!countBadge) return;

    const fileInput = document.getElementById("enrollImages");
    const capturedContainer = document.getElementById("capturedInputsContainer");

    const fileCount = fileInput && fileInput.files ? fileInput.files.length : 0;
    const capturedCount = capturedContainer
        ? capturedContainer.querySelectorAll('input[name="captured_images"]').length
        : 0;
    const total = fileCount + capturedCount;

    countBadge.textContent = `${total} image${total === 1 ? "" : "s"} ready`;
}

function initFormValidation() {
    const forms = document.querySelectorAll(".needs-validation");

    forms.forEach((form) => {
        form.addEventListener("submit", (event) => {
            let valid = form.checkValidity();

            if (form.id === "enrollForm") {
                const courseBoxes = form.querySelectorAll(".enroll-course-checkbox");
                if (courseBoxes.length > 0 && !form.querySelector(".enroll-course-checkbox:checked")) {
                    valid = false;
                    window.alert("Please select at least one enrolled course before submitting.");
                }
            }

            if (form.getAttribute("data-require-image") === "true") {
                const fileInput = form.querySelector('input[type="file"]');
                const capturedInputs = form.querySelectorAll('input[name="captured_images"]');
                const hasFiles = fileInput && fileInput.files && fileInput.files.length > 0;
                const hasCaptures = capturedInputs && capturedInputs.length > 0;
                if (!hasFiles && !hasCaptures) {
                    valid = false;
                    window.alert("Please upload at least one image or capture a webcam photo before submitting.");
                }
            }

            if (!valid) {
                event.preventDefault();
                event.stopPropagation();
            }

            form.classList.add("was-validated");
        });
    });
}
