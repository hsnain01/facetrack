"""Unit and Flask integration tests for strict per-course attendance isolation."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import unittest

os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", ".mplcache"),
)

import numpy as np
from PIL import Image

from app import create_app
from app.services import AttendancePipeline
from utils.crypto import generate_key
from utils.database import AttendanceDB
from utils.enrollment import EnrollmentManager
from utils.face_recognizer import FaceRecognizer


def _make_solid_png_bytes(rgb: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (128, 128), color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _data_url(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _unit_vec(index: int, secondary_index: int | None = None, secondary_weight: float = 0.0) -> np.ndarray:
    vec = np.zeros(512, dtype=np.float32)
    vec[index] = 1.0
    if secondary_index is not None and secondary_weight > 0.0:
        vec[secondary_index] = secondary_weight
    return vec / float(np.linalg.norm(vec))


class _FakeDetector:
    backend = "fake"

    def __init__(self) -> None:
        self.min_confidence = 0.6

    def detect_faces(self, frame: np.ndarray):
        return [{"bbox": (10, 10, 80, 80), "confidence": 0.99, "landmarks": {}, "kps": None}]

    def align_face(self, frame, bbox, target_size=(112, 112), landmarks=None, kps=None):
        return frame[: target_size[1], : target_size[0]]

    def draw_detections(self, frame: np.ndarray, detections):
        return frame.copy()


class _FakeRecognizer(FaceRecognizer):
    """Deterministic ArcFace-compatible recognizer driven by dominant pixel color."""

    def __init__(self) -> None:
        self.model_type = "arcface"
        self.arcface_model = "buffalo_sc"
        self._face_app = None

    def get_embedding(self, face_image: np.ndarray) -> np.ndarray:
        # BGR pixel channel averages determine which synthetic identity is presented.
        b, g, r = [float(v) for v in face_image.mean(axis=(0, 1))]
        if r > 180 and g < 80 and b < 80:
            # Alice base embedding (index 0)
            return _unit_vec(0)
        if b > 180 and r < 80 and g < 80:
            # Bob base embedding (index 1)
            return _unit_vec(1)
        if g > 180 and r > 180 and b < 80:
            # Alice with partial similarity (0.39) to Bob (index 1) and high (0.92) to Alice (index 0)
            return _unit_vec(0, secondary_index=1, secondary_weight=0.42)
        # Stranger (orthogonal index 10)
        return _unit_vec(10)


class _FakeLiveness:
    def __init__(self) -> None:
        self.blink_detector = type("BD", (), {"backend": "fake_blink"})()

    def check(self, face_image, frames_history=None, strategy="combined"):
        return {
            "is_live": True,
            "confidence": 0.95,
            "method_used": "combined",
            "texture_result": {"confidence": 0.95, "lbp_score": 0.94, "freq_score": 0.96},
            "blink_result": {"blink_count": 1},
        }


class CourseIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = self.tmp.name
        self.db_path = os.path.join(root, "attendance.db")
        self.key_path = os.path.join(root, ".encryption_key")
        self.emb_dir = os.path.join(root, "embeddings")
        self.flagged_dir = os.path.join(root, "flagged")
        self.key = generate_key(self.key_path)

        self.db = AttendanceDB(self.db_path)
        self.detector = _FakeDetector()
        self.recognizer = _FakeRecognizer()
        self.liveness = _FakeLiveness()
        self.enrollment = EnrollmentManager(
            db=self.db,
            recognizer=self.recognizer,
            detector=self.detector,
            data_dir=self.emb_dir,
            encryption_key=self.key,
        )
        self.pipeline = AttendancePipeline(
            db=self.db,
            detector=self.detector,
            recognizer=self.recognizer,
            liveness_checker=self.liveness,
            enrollment_manager=self.enrollment,
            flagged_folder=self.flagged_dir,
            accept_threshold=0.45,
            flag_threshold=0.35,
            liveness_threshold=0.55,
            min_margin=0.06,
        )

        self.alice_bytes = _make_solid_png_bytes((220, 20, 20))
        self.alice_lookalike_bob_bytes = _make_solid_png_bytes((220, 220, 20))
        self.bob_bytes = _make_solid_png_bytes((20, 20, 220))
        self.stranger_bytes = _make_solid_png_bytes((120, 120, 120))

        self.alice_id = self.enrollment.enroll_from_images(
            name="Alice Student",
            roll_no="CS-101",
            image_sources=[np.full((128, 128, 3), (20, 20, 220), dtype=np.uint8)],
            course="CS101 - Intro to Computer Science",
            consent_given=True,
        )

    def tearDown(self) -> None:
        self.db.close()
        self.tmp.cleanup()

    def test_unenrolled_student_cannot_mark_other_course_even_if_empty_or_populated(self) -> None:
        # Case 1: Target course ML has NO enrolled students at all
        res_empty = self.pipeline.process_attendance_frames(
            frames_bytes=[self.alice_bytes, self.alice_bytes],
            course="CS305 - Machine Learning",
        )
        self.assertTrue(res_empty["success"])
        face = res_empty["faces"][0]
        self.assertEqual(face["status"], "not_enrolled")
        self.assertFalse(face["marked"])
        self.assertFalse(face["flagged"])
        self.assertEqual(self.db.get_attendance(course="CS305 - Machine Learning"), [])
        self.assertEqual(self.db.get_flagged(course="CS305 - Machine Learning"), [])

        # Case 2: Enroll Bob ONLY in ML, then Alice still tries ML (even with partial similarity to Bob)
        self.enrollment.enroll_from_images(
            name="Bob ML",
            roll_no="CS-202",
            image_sources=[np.full((128, 128, 3), (220, 20, 20), dtype=np.uint8)],
            course="CS305 - Machine Learning",
            consent_given=True,
        )
        res_populated = self.pipeline.process_attendance_frames(
            frames_bytes=[self.alice_lookalike_bob_bytes, self.alice_lookalike_bob_bytes],
            course="CS305 - Machine Learning",
        )
        face2 = res_populated["faces"][0]
        self.assertEqual(face2["status"], "not_enrolled")
        self.assertEqual(face2["name"], "Alice Student")
        self.assertFalse(face2["marked"])
        self.assertFalse(face2["flagged"])
        self.assertEqual(self.db.get_attendance(course="CS305 - Machine Learning"), [])

        # Case 3: Alice marks attendance in her actual enrolled course CS101 -> Present
        res_enrolled = self.pipeline.process_attendance_frames(
            frames_bytes=[self.alice_bytes, self.alice_bytes],
            course="CS101 - Intro to Computer Science",
        )
        self.assertEqual(res_enrolled["faces"][0]["status"], "present")
        self.assertTrue(res_enrolled["faces"][0]["marked"])
        self.assertEqual(len(self.db.get_attendance(course="CS101 - Intro to Computer Science")), 1)

        # Case 4: Stranger is still rejected as unknown
        res_unknown = self.pipeline.process_attendance_frames(
            frames_bytes=[self.stranger_bytes, self.stranger_bytes],
            course="CS305 - Machine Learning",
        )
        self.assertEqual(res_unknown["faces"][0]["status"], "rejected")
        self.assertFalse(res_unknown["faces"][0]["marked"])

    def test_multi_course_enrollment_and_flask_endpoints(self) -> None:
        app = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-secret",
                "ADMIN_USERNAME": "admin",
                "ADMIN_PASSWORD": "secret",
                "DATABASE_PATH": self.db_path,
                "ENCRYPTION_KEY_PATH": self.key_path,
                "EMBEDDING_DIR": self.emb_dir,
                "FLAGGED_UPLOAD_FOLDER": self.flagged_dir,
                "DB": self.db,
                "DETECTOR": self.detector,
                "RECOGNIZER": self.recognizer,
                "LIVENESS": self.liveness,
                "ENROLLMENT_MANAGER": self.enrollment,
            }
        )
        client = app.test_client()

        # Before adding ML, Alice's HTTP check-in to ML must be rejected cleanly with 0 DB writes
        resp = client.post(
            "/api/attendance/live",
            json={
                "course": "CS305 - Machine Learning",
                "liveness_strategy": "combined",
                "frames": [_data_url(self.alice_bytes), _data_url(self.alice_bytes)],
            },
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertEqual(payload["faces"][0]["status"], "not_enrolled")
        self.assertFalse(payload["faces"][0]["marked"])
        self.assertEqual(self.db.get_attendance(course="CS305 - Machine Learning"), [])

        # Admin signs in and adds CS305 - Machine Learning to Alice's enrolled courses
        login_resp = client.post(
            "/admin/login",
            data={"username": "admin", "password": "secret"},
            follow_redirects=False,
        )
        self.assertEqual(login_resp.status_code, 302)

        update_resp = client.post(
            f"/students/{self.alice_id}/courses",
            data={
                "courses": [
                    "CS101 - Intro to Computer Science",
                    "CS305 - Machine Learning",
                ]
            },
            follow_redirects=False,
        )
        self.assertEqual(update_resp.status_code, 302)

        # Now Alice IS enrolled in ML, so check-in to ML marks Present
        resp_ok = client.post(
            "/api/attendance/live",
            json={
                "course": "CS305 - Machine Learning",
                "liveness_strategy": "combined",
                "frames": [_data_url(self.alice_bytes), _data_url(self.alice_bytes)],
            },
        )
        self.assertEqual(resp_ok.status_code, 200)
        self.assertEqual(resp_ok.get_json()["faces"][0]["status"], "present")
        self.assertEqual(len(self.db.get_attendance(course="CS305 - Machine Learning")), 1)

        # But Alice is STILL not enrolled in AI401 - Computer Vision
        resp_ai = client.post(
            "/api/attendance/live",
            json={
                "course": "AI401 - Computer Vision",
                "liveness_strategy": "combined",
                "frames": [_data_url(self.alice_bytes), _data_url(self.alice_bytes)],
            },
        )
        self.assertEqual(resp_ai.status_code, 200)
        self.assertEqual(resp_ai.get_json()["faces"][0]["status"], "not_enrolled")
        self.assertEqual(self.db.get_attendance(course="AI401 - Computer Vision"), [])

        # Enroll Charlie across multiple courses via POST /enroll form
        enroll_resp = client.post(
            "/enroll",
            data={
                "name": "Charlie Multi",
                "roll_no": "CS-303",
                "courses": [
                    "CS202 - Data Structures",
                    "CS305 - Machine Learning",
                ],
                "consent_given": "true",
                "captured_images": _data_url(self.stranger_bytes),
            },
            follow_redirects=False,
        )
        self.assertEqual(enroll_resp.status_code, 302)
        charlie = self.db.get_student_by_roll("CS-303")
        self.assertIsNotNone(charlie)
        self.assertEqual(
            charlie["courses"],
            ["CS202 - Data Structures", "CS305 - Machine Learning"],
        )

        # Students page renders course badges and course management modal
        students_resp = client.get("/students")
        self.assertEqual(students_resp.status_code, 200)
        self.assertIn("editCoursesModal", students_resp.get_data(as_text=True))

        # Audit logs page renders NOT_ENROLLED_REJECTED and UPDATE_STUDENT_COURSES cleanly
        logs_resp = client.get("/logs")
        self.assertEqual(logs_resp.status_code, 200)
        html = logs_resp.get_data(as_text=True)
        self.assertIn("NOT_ENROLLED_REJECTED", html)
        self.assertIn("UPDATE_STUDENT_COURSES", html)

    def test_legacy_database_backfills_student_courses(self) -> None:
        legacy_db_path = os.path.join(self.tmp.name, "legacy.db")
        import sqlite3

        conn = sqlite3.connect(legacy_db_path)
        conn.execute(
            """
            CREATE TABLE students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                roll_no TEXT UNIQUE NOT NULL,
                course TEXT NOT NULL DEFAULT 'CS101 - Intro to Computer Science',
                is_active BOOLEAN DEFAULT 1
            )
            """
        )
        conn.execute(
            "INSERT INTO students (name, roll_no, course) VALUES ('Legacy User', 'LEG-01', 'CS202 - Data Structures')"
        )
        conn.commit()
        conn.close()

        migrated = AttendanceDB(legacy_db_path)
        try:
            student = migrated.get_student_by_roll("LEG-01")
            self.assertIsNotNone(student)
            self.assertEqual(student["courses"], ["CS202 - Data Structures"])
        finally:
            migrated.close()


if __name__ == "__main__":
    unittest.main()
