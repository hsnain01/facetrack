# Security Threat Model — Automated Attendance via Face Recognition

## 1. Scope & Security Objectives

This document analyzes the security posture of the **Automated Attendance via Face Recognition** system across presentation attacks (spoofing), enrollment-stage abuse, ML-specific evasion, network interception, and local data compromise.

**Core Security Objectives:**
1. **Integrity of Attendance Records:** Prevent unauthorized proxy attendance via physical or digital spoofing, enrollment tampering, or request replay.
2. **Confidentiality of Biometric Templates:** Protect irreversible facial characteristics (512-D ArcFace embeddings and enrollment images) against unauthorized disclosure.
3. **Availability & Fairness:** Ensure legitimate students are not locked out by DoS or false rejections, while maintaining human-in-the-loop review for flagged anomalies.

---

## 2. Data Flow & Trust Boundaries

### Data Flow Overview

1. **Capture (Client / Sensor):** Webcam hardware or browser file upload captures RGB frames (`640×480` or `1280×720`) and transmits them over HTTP/HTTPS to the Flask backend.
2. **Detection & Alignment (Inference Engine):** MediaPipe detects face bounding boxes and facial landmarks; an affine similarity transform normalizes each crop to `112×112`.
3. **Feature Extraction & Matching (Inference Engine):** ArcFace (`w600k_r50.onnx`) computes a 512-D L2-normalized embedding. Stored embeddings are read from SQLite and decrypted in memory using the local Fernet key to compute cosine similarity.
4. **Liveness Evaluation (PAD Engine):** Concurrently, the LBP classifier inspects surface micro-texture and the EAR tracker verifies eye blinking over consecutive frames.
5. **Decision & Persistence (Application / Storage):** Based on similarity (`>= 0.45`) and liveness outcomes, attendance is committed to SQLite, rejected, or queued in `flagged_events`. Administrators view dashboards and export CSVs through authenticated routes.

### Trust Boundaries Diagram

```text
+-----------------------------------------------------------------------------+
| UNTRUSTED ZONE: Physical Environment & Client Browser (TB-1)                |
|  [Physical Subject / Attacker] ---> [Webcam / Browser Upload Form]          |
+--------------------------------------+--------------------------------------+
                                       |  <-- Trust Boundary 1 (TB-1):
                                       |      Unauthenticated camera sensor &
                                       |      client-to-server HTTP/HTTPS link
                                       v
+-----------------------------------------------------------------------------+
| APPLICATION & INFERENCE ZONE: Flask Server & ML Pipeline (TB-2)             |
|  [Flask Routes & Session Auth]                                              |
|       |                                                                     |
|       +---> [MediaPipe Detector & Aligner]                                  |
|       +---> [ArcFace ONNX Inference]                                        |
|       +---> [Liveness Engine: LBP Texture + EAR Blink]                      |
|       +---> [Decision Policy: Accept / Reject / Flag]                       |
+-------------------+-----------------------------------+---------------------+
                    |                                   |
    <-- TB-3: Admin Auth Boundary                       | <-- TB-4: Storage & Key Boundary
                    v                                   v
+---------------------------------------+   +---------------------------------+
| ADMIN & EXPORT INTERFACE              |   | LOCAL PERSISTENCE LAYER         |
|  - Enrollment & Deletion Endpoints    |   |  - SQLite DB (data/*.db)        |
|  - Flagged Queue Review               |   |  - Fernet Encrypted Embeddings  |
|  - CSV Attendance Export              |   |  - data/.encryption_key         |
+---------------------------------------+   +---------------------------------+
```

**Trust Boundary Definitions:**
- **TB-1 (Sensor & Network Boundary):** Separates physical subjects and client browsers (which can present spoof artifacts, manipulated uploads, or sniffed/replayed network traffic) from the server.
- **TB-2 (Inference Boundary):** Separates raw untrusted pixel inputs from trusted identity and liveness decisions.
- **TB-3 (Administrative Privilege Boundary):** Separates general attendance kiosks from privileged admin actions (enrollment, deletion, flag overrides, CSV export).
- **TB-4 (Storage & Cryptographic Boundary):** Separates application runtime memory from persisted SQLite tables and the Fernet key file.

---

## 3. Threat & Attack Analysis

### 3.1 Printed Photo Replay

- **Description:** An attacker prints a high-resolution photograph (matte or glossy paper, or a cutout face mask) of an enrolled student and holds it in front of the webcam to mark attendance fraudulently.
- **Likelihood:** **High** — Student photos are easily obtainable from social media or university directories, and printing requires negligible technical skill or cost.
- **Impact:** **Medium** — Enables unauthorized proxy attendance for an individual student in a single session, undermining academic integrity.
- **Mitigation Strategy:**
  - **Implemented:** **LBP micro-texture analysis** detects halftone printing dots, paper grain, and flat specular reflection differences; **EAR blink detection** rejects static photos that cannot produce a natural eye-blink transition within the capture window.
  - **Operational:** Require live webcam capture (disable static image upload on attendance kiosks) and station kiosks in supervised classroom sightlines.

---

### 3.2 Digital Screen Replay

- **Description:** An attacker displays a still photograph of an enrolled student on a smartphone, tablet, or laptop screen in front of the webcam.
- **Likelihood:** **High** — Virtually every student carries a high-DPI smartphone capable of displaying sharp facial images immediately.
- **Impact:** **Medium** — Allows rapid, repeatable proxy attendance without physical printing artifacts.
- **Mitigation Strategy:**
  - **Implemented:** **LBP multi-scale texture classifier** captures LCD/OLED subpixel grid periodicity, moiré interference patterns, and screen backlight glare; **EAR blink detection** blocks static displayed images.
  - **Operational:** Enforce a minimum face-size threshold and randomized prompt timing (e.g., requiring a natural blink within a 2–3 second window) while routing failed liveness checks to `flagged_events`.

---

### 3.3 Video Replay

- **Description:** An attacker records a short video clip of an enrolled student blinking naturally (or generates a talking-head video) and plays it back on a high-resolution screen in front of the attendance camera.
- **Likelihood:** **Medium** — Requires either recording the target student beforehand or sourcing a front-facing video, plus avoiding visible screen bezels in frame.
- **Impact:** **High** — Specifically engineered to defeat blink-only liveness detectors; if successful, grants full fraudulent attendance and undermines trust in automated verification.
- **Mitigation Strategy:**
  - **Implemented:** **Dual-layer PAD** ensures blink detection alone is never sufficient—LBP texture analysis runs concurrently on every frame to catch screen bezel edges, moiré patterns, color-gamut compression, and emissive screen specular highlights.
  - **Recommended Enhancement:** Add **challenge-response liveness** (e.g., randomized head-pose prompt such as slight left/right turn or smile) and frame-difference optical flow checks to detect flat 2D planar motion of a held device.

---

### 3.4 3D Mask Attack

- **Description:** An attacker wears a custom-fabricated 3D silicone, latex, resin, or sculpted paper mask modeled after an enrolled student's facial geometry, often with eye cutouts allowing the wearer's real eyes to blink behind the mask.
- **Likelihood:** **Low** — High-fidelity 3D masks are expensive (\$200–\$2,000+), slow to manufacture, visually conspicuous in a classroom, and impractical for routine student proxy attendance.
- **Impact:** **High** — Defeats simple 2D planar checks and eye-cutout blink checks simultaneously if surface texture looks plausible.
- **Mitigation Strategy:**
  - **Implemented:** **LBP micro-texture analysis** flags unnatural synthetic surface smoothness, rigid pore absence, and seam boundaries around eye/mouth cutouts; **ArcFace similarity scoring** often drops below `0.45` due to mask geometry distortion.
  - **Operational & Hardware:** In-classroom supervision makes wearing a 3D mask socially detectable; for high-security deployments beyond a standard laptop webcam, upgrade to RGB-D depth cameras or NIR (near-infrared) illumination sensors.

---

### 3.5 Enrollment Fraud

- **Description:** During onboarding, a malicious user enrolls an attacker's face under a victim's Student ID, submits an image of someone else, or uploads adversarial/blurred images to poison the gallery template.
- **Likelihood:** **Medium** — If self-service enrollment is exposed without strong authentication or proctor verification, students could collude to swap faces during registration.
- **Impact:** **High** — Compromises the root of trust for the entire semester; once an attacker's embedding is bound to a victim's ID, every subsequent attendance check legitimately passes both recognition and liveness.
- **Mitigation Strategy:**
  - **Implemented:** Enrollment requires **admin/instructor session authorization**, signed informed consent tracking (`consent_signed = 1`), and multi-frame quality checks (minimum face resolution, single-face-only check during enrollment, alignment confidence).
  - **Operational:** Require in-person ID card verification by the instructor/TA at enrollment time and log every enrollment and re-enrollment event in `audit_logs`.

---

### 3.6 Database Theft

- **Description:** An attacker gains unauthorized read access to the host filesystem or steals a backup copy of `data/attendance.db` and attempts to extract student identities, attendance histories, or biometric embeddings (e.g., to perform template inversion/reconstruction attacks).
- **Likelihood:** **Low–Medium** — Local workstation compromise, shared lab computers, or accidental inclusion of database files in git commits or backups can expose stored artifacts.
- **Impact:** **High** — Facial embeddings are permanently linked biometric identifiers that cannot be revoked or reissued; exposure violates student privacy and institutional ethics policies.
- **Mitigation Strategy:**
  - **Implemented:**
    - **Fernet Encryption at Rest:** All stored 512-D embeddings are encrypted (`AES-128-CBC` + `HMAC-SHA256`) prior to SQLite insertion, rendering raw DB dumps useless without the separate key.
    - **Key & Data Exclusion:** `.gitignore` explicitly blocks `data/*.db`, `data/embeddings/*`, `data/enrolled/*`, and `data/.encryption_key`.
    - **Data Minimization & Retention:** Raw enrollment photos are deleted after embedding extraction, and expired records are purged automatically (`RETENTION_DAYS`).
  - **Operational:** Restrict `data/.encryption_key` with `chmod 600`, store keys outside backups or in OS keychain/env secrets in production, and enable full-disk encryption (FileVault / BitLocker / LUKS).

---

### 3.7 Adversarial Examples

- **Description:** An attacker presents carefully crafted physical perturbations (e.g., adversarial eyeglass frames, patterned patches, stickers, or digitally perturbed uploaded images) designed to cause ArcFace to misclassify an attacker as a target student (dodging or impersonation) or fool the LBP/liveness classifier.
- **Likelihood:** **Low** — Generating reliable physical-world adversarial attacks robust to webcam lighting, distance, and affine alignment requires white-box access to the exact `w600k_r50.onnx` weights and physical printing calibration.
- **Impact:** **Medium–High** — Could allow targeted impersonation or systematic evasion of attendance logging if left unchecked.
- **Mitigation Strategy:**
  - **Implemented:** **Affine 5-point alignment + 112×112 resampling** disrupts fragile pixel-level digital perturbations; **multi-stage validation** requires simultaneous agreement across MediaPipe landmarks, ArcFace cosine similarity (`>= 0.45`), LBP texture, and EAR blinking; anomalous scores (`0.35–0.45`) or occluded landmarks trigger `flagged_events` review.
  - **Operational:** Disable arbitrary raw file uploads for attendance marking (prefer live webcam capture), keep model weights private on the server side, and flag accessories obscuring periorbital/cheek regions.

---

### 3.8 Man-in-the-Middle (MitM)

- **Description:** On a shared campus Wi-Fi or local network, an attacker intercepts traffic between a client browser/kiosk and the Flask server to sniff facial frames, steal admin session cookies, or inject/replay previously captured genuine frames to fake attendance.
- **Likelihood:** **Medium** — If the Flask app is bound to `0.0.0.0` over plain HTTP on an untrusted campus LAN, passive sniffing and ARP-spoofing MitM attacks are straightforward.
- **Impact:** **High** — Exposes live facial biometrics in transit, enables replay injection of valid student frames, and risks full admin dashboard takeover (allowing arbitrary record tampering or mass data exfiltration).
- **Mitigation Strategy:**
  - **Implemented / Configured:** Bind development/single-machine deployments strictly to `127.0.0.1` (loopback) so traffic never traverses the network; configure Flask session cookies with `HttpOnly`, `SameSite=Lax`, and `Secure` flags.
  - **Production Deployment Requirement:** Terminate **TLS 1.2/1.3 (HTTPS)** via a reverse proxy (Nginx / Caddy) for any multi-device LAN deployment, enforce CSRF protection on all state-changing forms, and attach short-lived cryptographic nonces/timestamps to frame submissions to prevent HTTP replay.

---

## 4. Threat Summary Matrix

| Threat / Attack Vector | Trust Boundary | Likelihood | Impact | Primary Implemented Mitigations |
| :--- | :--- | :--- | :--- | :--- |
| **Printed Photo Replay** | TB-1 → TB-2 | High | Medium | LBP micro-texture analysis + EAR blink verification |
| **Digital Screen Replay** | TB-1 → TB-2 | High | Medium | LBP moiré/subpixel detection + EAR blink verification |
| **Video Replay** | TB-1 → TB-2 | Medium | High | Dual PAD (LBP screen texture check alongside blink); flag queue |
| **3D Mask** | TB-1 → TB-2 | Low | High | LBP skin texture vs synthetic material + ArcFace geometry drop |
| **Enrollment Fraud** | TB-3 | Medium | High | Admin-gated enrollment, signed consent, multi-frame checks, audit logs |
| **Database Theft** | TB-4 | Low–Medium | High | Fernet embedding encryption, `.gitignore` exclusions, retention purge |
| **Adversarial Examples** | TB-1 → TB-2 | Low | Medium–High | Live capture, affine alignment resampling, multi-signal PAD & flagging |
| **Man-in-the-Middle (MitM)** | TB-1 / TB-3 | Medium | High | Loopback binding (`127.0.0.1`) locally; TLS + secure cookies over LAN |
