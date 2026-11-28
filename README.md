# Automated Attendance via Face Recognition

## Overview

**Automated Attendance via Face Recognition** is a privacy-preserving biometric attendance system with multi-strategy anti-spoofing (liveness detection), built for the Artificial Intelligence **Complex Computing Problem (CCP)** assignment.

It combines:
- **Face Detection & Alignment:** MediaPipe Tasks (`blaze_face_short_range.tflite`) + InsightFace SCRFD (`det_500m.onnx`) + OpenCV Haar Cascade fallback, with 5-point similarity-transform alignment.
- **Face Recognition:** **ArcFace** (`InsightFace buffalo_sc` MobileFaceNet, 512-D L2-normalized embeddings) compared against a classical **LBPH** (`cv2.face.LBPHFaceRecognizer_create`) baseline.
- **Dual Anti-Spoofing (Liveness):**
  1. **Texture & Frequency Analysis:** Uniform Local Binary Patterns (`LBP`) + 2D FFT spectral & moiré artifact cues (`TextureLivenessDetector`).
  2. **Eye-Blink Challenge (EAR):** MediaPipe Tasks `FaceLandmarker` (478 landmarks + blink blendshapes) computing Eye Aspect Ratio (`BlinkDetector`).
- **Privacy-by-Design:** Fernet-encrypted biometric templates (`AES-128-CBC + HMAC-SHA256`), raw enrollment photo minimization, configurable retention expiration (`RETENTION_DAYS`), audit logging (`access_logs`), and one-click GDPR erasure.

---

## Features

- **Student Enrollment (`/enroll`):** Multi-image upload or webcam capture with mandatory signed consent checkbox, single-face enforcement, averaged normalized 512-D template, Fernet encryption, and automatic raw photo disposal.
- **Live Webcam Anti-Spoofing Check-In (`/attendance#live-camera`):** Captures a 6-frame (~1.5 s) burst and evaluates both LBP+FFT texture and eye-blink EAR simultaneously.
- **Multi-Face Classroom Photo Upload (`/attendance`):** Detects **all** faces in a single frame, marks verified students with duplicate-entry prevention, rejects unknown persons (`< 0.35`) without guessing, and flags borderline/spoof cases (`[0.35, 0.45)` or failed liveness).
- **Teacher Admin Review (`/review`) & CSV Export (`/attendance/export`):** Displays face crop snapshots of flagged cases for manual Confirm/Reject override and exports filtered CSV attendance logs.
- **Student Management (`/students`) & Audit Logs (`/logs`):** Retention cleanup trigger, GDPR profile deletion, and full security/privacy event log.

---

## System Architecture

```text
Frame(s) -> Face Detection (MediaPipe Tasks / InsightFace SCRFD / Haar)
         -> 5-Point Alignment (112x112)
         -> Embedding Extraction (ArcFace 512-D or LBPH baseline)
         -> Open-Set Matching vs. Fernet-Decrypted Gallery (Cosine Similarity)
         -> Dual Liveness Check (LBP+FFT Texture + MediaPipe FaceLandmarker EAR Blink)
         -> Policy Decision:
              * score >= 0.45 and is_live       -> ACCEPT (Present, duplicate-checked)
              * 0.35 <= score < 0.45 or !live   -> FLAG (Saved crop -> Teacher Review Queue)
              * score < 0.35                    -> REJECT ("Unknown" - never forced to nearest ID)
```

---

## Installation & Setup

### Prerequisites
- Python 3.9+
- Webcam (optional for image-upload testing; required for live check-in)

### Setup Steps
```bash
cd /Users/husnain/.gemini/antigravity/scratch/face-attendance-system
pip3 install -r requirements.txt
```

- **InsightFace (`buffalo_sc`):** Downloads automatically on first initialization (~14.6 MB into `~/.insightface/models/buffalo_sc/`).
- **MediaPipe Tasks Models:** Stored in `models/mediapipe/` (`blaze_face_short_range.tflite` and `face_landmarker.task`).

---

## Running the Web Application

```bash
python3 run.py --port 5001
```
*(Port `5001` is the default to avoid macOS AirPlay Receiver on port `5000`. Use `--host 0.0.0.0` only on trusted networks or behind HTTPS.)*

### Run Persistently in Background (macOS LaunchAgent)
To keep `http://127.0.0.1:5001` running even when terminals/IDEs are closed (and auto-start on login):
```bash
./scripts/install_service.sh     # Install & start com.facetrack.attendance
./scripts/uninstall_service.sh   # Stop & remove background service
```
*(If macOS prompts "Background Items Added", enable **`python3`** under **System Settings → General → Login Items & Extensions → Allow in the Background**. Alternatively, double-click **`Start_FaceTrack.command`** to launch it cleanly in Terminal.app without needing Background Login Item permissions.)*

Open in browser: **`http://127.0.0.1:5001`**

### Pages
| Route | Description |
|-------|-------------|
| `/` | Dashboard with attendance stats, active pipeline thresholds, and recent records |
| `/enroll` | Enroll students via upload or webcam with mandatory consent confirmation |
| `/attendance` | Live multi-frame webcam check-in, multi-face classroom photo upload, filters, and CSV export |
| `/review` | Teacher review queue with flagged face crop thumbnails (Confirm / Reject + notes) |
| `/students` | Active student roster, retention expiry dates, manual cleanup, and GDPR Delete |
| `/logs` | Immutable privacy & security audit trail (`access_logs`) |

---

## Evaluation & Reproduction Steps

Run the full biometric & anti-spoofing evaluation suite (FAR/FRR, EER, ROC/DET curves, Precision/Recall/F1, APCER/BPCER, ablation, latency, and error analysis):

### 1. Public Benchmark Comparison (AT&T Olivetti Faces — ArcFace vs. LBPH)
```bash
python3 evaluation/run_evaluation.py --benchmark-olivetti --compare-models
```

### 2. Custom Classroom Dataset Evaluation
Organize your consented dataset under `data/test/`:
- `data/test/genuine/` (pairs of same-person photos)
- `data/test/impostor/` (pairs of different/unknown people)
- `data/test/live/` (bona fide live captures)
- `data/test/spoof/` (printed photos, phone screen replays, video replays)

Then run:
```bash
python3 evaluation/run_evaluation.py --test-dir data/test --compare-models
```

### 3. Dry-Run Synthetic Verification
```bash
python3 evaluation/run_evaluation.py --synthetic
```

All generated plots (`roc_curve.png`, `det_curve.png`, `far_frr_curve.png`, `liveness_distributions.png`) and `evaluation_summary.json` are saved under `evaluation/results/`.

---

## Project Structure

```text
face-attendance-system/
├── .gitignore
├── README.md
├── config.py                     # Operating thresholds, retention days, model choices
├── requirements.txt
├── run.py                        # CLI entry point (Flask server + key & dir setup)
├── app/
│   ├── __init__.py               # Flask app factory wiring utils/ modules
│   ├── routes.py                 # Web routes + /api/attendance/live + /api/stats
│   ├── services.py               # AttendancePipeline (multi-face, duplicate guard, PAD)
│   ├── static/
│   │   ├── css/style.css
│   │   ├── js/main.js            # Webcam enrollment & 6-frame live attendance burst
│   │   └── uploads/flagged/      # Flagged face crop snapshots for teacher review
│   └── templates/                # base, dashboard, enroll, attendance, review, students, logs
├── data/
│   ├── .encryption_key           # Local Fernet key (chmod 600, gitignored)
│   ├── attendance.db             # SQLite DB (encrypted templates, attendance, access_logs)
│   ├── embeddings/               # Fernet-encrypted .enc templates
│   ├── enrolled/
│   ├── spoof/
│   └── test/
├── docs/
│   ├── consent_form.md           # Informed consent template
│   └── threat_model.md           # Threat & attack analysis (likelihood, impact, mitigations)
├── evaluation/
│   ├── metrics.py                # FAR, FRR, EER, ROC/DET, APCER/BPCER, fairness, ablation
│   └── run_evaluation.py         # CLI evaluation & ArcFace vs. LBPH benchmark runner
├── models/
│   └── mediapipe/                # blaze_face_short_range.tflite & face_landmarker.task
└── utils/
    ├── crypto.py                 # Fernet key generation & embedding encryption/decryption
    ├── database.py               # Thread-safe AttendanceDB + retention + audit logs
    ├── enrollment.py             # Single-face enforcement & encrypted template management
    ├── face_detector.py          # MediaPipe Tasks / InsightFace SCRFD / Haar detector + align
    ├── face_recognizer.py        # ArcFace (buffalo_sc/l) + LBPH + three-zone open-set policy
    └── liveness_detector.py      # TextureLivenessDetector (LBP+FFT) & BlinkDetector (EAR)
```
