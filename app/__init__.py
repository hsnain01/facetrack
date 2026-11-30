"""Flask application factory wiring together detection, recognition, liveness, and encrypted storage."""

from __future__ import annotations

import logging
import os
from typing import Any, Mapping, Optional

from flask import Flask, session

from app.services import AttendancePipeline
from config import Config
from utils.crypto import generate_key, load_key
from utils.database import AttendanceDB
from utils.enrollment import EnrollmentManager
from utils.face_detector import FaceDetector
from utils.face_recognizer import FaceRecognizer
from utils.liveness_detector import LivenessChecker

logger = logging.getLogger(__name__)


def _ensure_encryption_key(key_path: str) -> bytes:
    if os.path.exists(key_path):
        try:
            return load_key(key_path)
        except ValueError:
            pass
    return generate_key(key_path)


def create_app(config: Optional[Any] = None) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config["TEMPLATES_AUTO_RELOAD"] = True

    app.config.from_object(Config)
    if config is not None:
        if isinstance(config, Mapping):
            app.config.update(config)
        elif config is not Config:
            app.config.from_object(config)

    for folder_key in (
        "UPLOAD_FOLDER",
        "ENROLLMENT_FOLDER",
        "ATTENDANCE_UPLOAD_FOLDER",
        "FLAGGED_UPLOAD_FOLDER",
        "EMBEDDING_DIR",
        "ENROLLMENT_DIR",
        "MEDIAPIPE_MODEL_DIR",
    ):
        folder_path = app.config.get(folder_key)
        if folder_path:
            os.makedirs(folder_path, exist_ok=True)

    # Privacy-by-design: load or generate Fernet encryption key
    encryption_key = _ensure_encryption_key(app.config["ENCRYPTION_KEY_PATH"])

    # Database & automatic retention cleanup
    db = app.config.get("DB") or AttendanceDB(
        db_path=app.config["DATABASE_PATH"],
        retention_days=int(app.config.get("RETENTION_DAYS", 120)),
    )
    purged = db.cleanup_expired()
    if purged:
        logger.info("Retention cleanup removed %d expired biometric profile(s).", purged)

    # Recognition engine (ArcFace buffalo_sc or LBPH)
    recognizer = app.config.get("RECOGNIZER") or FaceRecognizer(
        model_type=str(app.config.get("RECOGNITION_MODEL", "arcface")),
        arcface_model=str(app.config.get("ARCFACE_MODEL_NAME", "buffalo_sc")),
    )

    # Face detector (MediaPipe Tasks / InsightFace SCRFD / Haar) sharing InsightFace app if loaded
    detector = app.config.get("DETECTOR") or FaceDetector(
        min_confidence=float(app.config.get("FACE_DETECTION_CONFIDENCE", 0.60)),
        backend=str(app.config.get("DETECTOR_BACKEND", "auto")),
        insightface_app=recognizer.face_app,
    )

    # Dual-strategy anti-spoofing (LBP+FFT texture + MediaPipe FaceLandmarker EAR blink)
    liveness = app.config.get("LIVENESS") or LivenessChecker(
        texture_threshold=float(app.config.get("TEXTURE_THRESHOLD", 0.55)),
        ear_threshold=float(app.config.get("BLINK_EAR_THRESHOLD", 0.21)),
        high_spoof_threshold=float(app.config.get("HIGH_SPOOF_THRESHOLD", 0.35)),
    )

    enrollment_manager = app.config.get("ENROLLMENT_MANAGER") or EnrollmentManager(
        db=db,
        recognizer=recognizer,
        detector=detector,
        data_dir=app.config["EMBEDDING_DIR"],
        encryption_key=encryption_key,
    )

    pipeline = AttendancePipeline(
        db=db,
        detector=detector,
        recognizer=recognizer,
        liveness_checker=liveness,
        enrollment_manager=enrollment_manager,
        flagged_folder=app.config["FLAGGED_UPLOAD_FOLDER"],
        accept_threshold=float(app.config.get("RECOGNITION_THRESHOLD", 0.45)),
        flag_threshold=float(app.config.get("FLAG_THRESHOLD", 0.35)),
        liveness_threshold=float(app.config.get("LIVENESS_THRESHOLD", 0.55)),
        min_margin=float(app.config.get("IDENTITY_MARGIN_THRESHOLD", 0.06)),
    )

    app.config["ENCRYPTION_KEY"] = encryption_key
    app.config["DB"] = db
    app.config["DETECTOR"] = detector
    app.config["RECOGNIZER"] = recognizer
    app.config["LIVENESS"] = liveness
    app.config["ENROLLMENT_MANAGER"] = enrollment_manager
    app.config["PIPELINE"] = pipeline

    app.db = db  # type: ignore[attr-defined]
    app.detector = detector  # type: ignore[attr-defined]
    app.recognizer = recognizer  # type: ignore[attr-defined]
    app.liveness = liveness  # type: ignore[attr-defined]
    app.pipeline = pipeline  # type: ignore[attr-defined]

    from app.routes import main as main_blueprint

    app.register_blueprint(main_blueprint)

    @app.context_processor
    def inject_nav_counts() -> dict[str, Any]:
        is_admin = bool(session.get("is_admin", False))
        admin_user = str(session.get("admin_user", "")) if is_admin else ""
        nav_flagged_count = app.db.get_stats()["flagged_count"] if is_admin else 0
        return {
            "is_admin": is_admin,
            "admin_user": admin_user,
            "nav_flagged_count": nav_flagged_count,
        }

    return app
