"""Central configuration for the Automated Face Recognition Attendance System."""

import os


class Config:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    SECRET_KEY = os.environ.get("SECRET_KEY", "face-attendance-dev-key-2024")
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    ADMIN_USERNAME = os.environ.get("FACETRACK_ADMIN_USER", "admin")
    ADMIN_PASSWORD = os.environ.get("FACETRACK_ADMIN_PASS", "admin123")
    HOST = os.environ.get("FLASK_HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    PORT = int(os.environ.get("PORT", os.environ.get("FLASK_PORT", "5001")))

    # Storage paths
    DATABASE_PATH = os.path.join(BASE_DIR, "data", "attendance.db")
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "app", "static", "uploads")
    ENROLLMENT_FOLDER = os.path.join(UPLOAD_FOLDER, "enrollment")
    ATTENDANCE_UPLOAD_FOLDER = os.path.join(UPLOAD_FOLDER, "attendance")
    FLAGGED_UPLOAD_FOLDER = os.path.join(UPLOAD_FOLDER, "flagged")
    ENROLLMENT_DIR = os.path.join(BASE_DIR, "data", "enrolled")
    EMBEDDING_DIR = os.path.join(BASE_DIR, "data", "embeddings")
    MEDIAPIPE_MODEL_DIR = os.path.join(BASE_DIR, "models", "mediapipe")
    ENCRYPTION_KEY_PATH = os.path.join(BASE_DIR, "data", ".encryption_key")
    LOG_FILE = os.path.join(BASE_DIR, "data", "access.log")

    # Upload constraints
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

    # Recognition & open-set operating points (cosine similarity)
    RECOGNITION_MODEL = os.environ.get("RECOGNITION_MODEL", "arcface")  # 'arcface' or 'lbph'
    ARCFACE_MODEL_NAME = os.environ.get("ARCFACE_MODEL_NAME", "buffalo_sc")  # 'buffalo_sc' or 'buffalo_l'
    DETECTOR_BACKEND = os.environ.get("DETECTOR_BACKEND", "auto")  # 'auto', 'insightface', 'mediapipe', 'haar'
    RECOGNITION_THRESHOLD = float(os.environ.get("RECOGNITION_THRESHOLD", "0.45"))
    FLAG_THRESHOLD = float(os.environ.get("FLAG_THRESHOLD", "0.35"))
    IDENTITY_MARGIN_THRESHOLD = float(os.environ.get("IDENTITY_MARGIN_THRESHOLD", "0.06"))
    FACE_DETECTION_CONFIDENCE = float(os.environ.get("FACE_DETECTION_CONFIDENCE", "0.60"))

    # Anti-spoofing / Liveness thresholds
    LIVENESS_THRESHOLD = float(os.environ.get("LIVENESS_THRESHOLD", "0.55"))
    TEXTURE_THRESHOLD = float(os.environ.get("TEXTURE_THRESHOLD", "0.55"))
    HIGH_SPOOF_THRESHOLD = float(os.environ.get("HIGH_SPOOF_THRESHOLD", "0.35"))
    BLINK_EAR_THRESHOLD = float(os.environ.get("BLINK_EAR_THRESHOLD", "0.21"))
    LIVENESS_METHODS = ["texture", "blink"]

    # Privacy-by-design settings
    RETENTION_DAYS = int(os.environ.get("RETENTION_DAYS", "120"))
    KEEP_RAW_ENROLLMENT_IMAGES = os.environ.get("KEEP_RAW_ENROLLMENT_IMAGES", "false").lower() == "true"
    KEEP_VERIFIED_ATTENDANCE_IMAGES = os.environ.get("KEEP_VERIFIED_ATTENDANCE_IMAGES", "false").lower() == "true"

    # Default academic courses
    DEFAULT_COURSES = [
        "CS101 - Intro to Computer Science",
        "CS202 - Data Structures",
        "CS305 - Machine Learning",
        "AI401 - Computer Vision",
    ]
