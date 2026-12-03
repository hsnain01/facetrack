"""Student face enrollment and encrypted embedding storage management."""

from __future__ import annotations

import logging
import os
import pickle
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from utils.crypto import decrypt_embedding, encrypt_embedding
from utils.database import AttendanceDB, normalize_course_list

logger = logging.getLogger(__name__)


def _entry_enrolled_courses(entry: Dict[str, Any]) -> List[str]:
    """Return normalized list of courses an enrolled gallery entry belongs to."""
    return normalize_course_list(
        courses=entry.get("courses"),
        primary_course=entry.get("course"),
    )


class EnrollmentManager:
    """Handles student enrollment from images, encrypted persistence, and gallery refresh."""

    def __init__(
        self,
        db: AttendanceDB,
        recognizer: Any,
        data_dir: str,
        encryption_key: Optional[Union[bytes, str]] = None,
        detector: Any = None,
    ) -> None:
        self.db = db
        self.recognizer = recognizer
        self.detector = detector
        self.data_dir = data_dir
        self.encryption_key = encryption_key
        os.makedirs(self.data_dir, exist_ok=True)
        self._embeddings: Dict[int, Dict[str, Any]] = {}
        self.refresh_database()

    @staticmethod
    def _sanitize_roll_no(roll_no: str) -> str:
        cleaned = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in str(roll_no).strip()
        )
        return cleaned or "student"

    @staticmethod
    def _load_image(image_input: Union[str, np.ndarray]) -> np.ndarray:
        if isinstance(image_input, np.ndarray):
            return image_input
        img = cv2.imread(str(image_input))
        if img is not None:
            return img
        from PIL import Image, ImageOps

        with Image.open(image_input) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

    def extract_single_face_embedding(
        self, image_source: Union[str, np.ndarray]
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Detect face(s) in an image, enforce single-face rule, align, and embed.

        Returns:
            ``(embedding, error_reason)``. If valid, ``error_reason`` is None.
        """
        try:
            bgr = self._load_image(image_source)
        except Exception as exc:
            return None, f"Could not decode image: {exc}"

        if self.detector is not None:
            detections = self.detector.detect_faces(bgr)
            if not detections:
                return None, "No face detected"
            if len(detections) > 1:
                return None, f"Multiple faces ({len(detections)}) detected; enrollment requires one face per image"
            det = detections[0]
            face_crop = self.detector.align_face(
                bgr,
                det["bbox"],
                target_size=(112, 112),
                landmarks=det.get("landmarks"),
                kps=det.get("kps"),
            )
            emb = self.recognizer.get_embedding(face_crop)
        else:
            emb = self.recognizer.get_embedding(bgr)

        arr = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return arr, None

    def _save_embedding_file(self, roll_no: str, embedding: np.ndarray) -> str:
        safe_roll = self._sanitize_roll_no(roll_no)
        os.makedirs(self.data_dir, exist_ok=True)
        if self.encryption_key is not None:
            file_path = os.path.join(self.data_dir, f"{safe_roll}.enc")
            encrypted = encrypt_embedding(embedding, self.encryption_key)
            with open(file_path, "wb") as f:
                f.write(encrypted)
        else:
            file_path = os.path.join(self.data_dir, f"{safe_roll}.pkl")
            with open(file_path, "wb") as f:
                pickle.dump(embedding, f, protocol=pickle.HIGHEST_PROTOCOL)
        return file_path

    def enroll_from_images(
        self,
        name: str,
        roll_no: str,
        image_sources: Sequence[Union[str, np.ndarray]],
        course: str = "CS101 - Intro to Computer Science",
        consent_given: bool = True,
        image_paths_to_record: Optional[List[str]] = None,
        courses: Optional[Sequence[str]] = None,
    ) -> int:
        """Detect faces across images, compute averaged template, encrypt, and persist."""
        if not consent_given:
            raise ValueError("Signed informed consent is required prior to biometric enrollment.")
        if not name or not str(name).strip():
            raise ValueError("Student name must not be empty.")
        if not roll_no or not str(roll_no).strip():
            raise ValueError("Student roll_no must not be empty.")
        if not image_sources:
            raise ValueError("At least one image is required for enrollment.")

        enrolled_courses = normalize_course_list(courses=courses, primary_course=course)
        if not enrolled_courses:
            raise ValueError("At least one enrolled course must be selected.")
        primary_course = enrolled_courses[0]

        embeddings: List[np.ndarray] = []
        errors: List[str] = []
        for src in image_sources:
            emb, err = self.extract_single_face_embedding(src)
            if emb is not None:
                embeddings.append(emb)
            elif err:
                errors.append(err)

        if not embeddings:
            detail = "; ".join(errors[:3]) if errors else "No usable face found"
            raise ValueError(f"Enrollment failed: {detail}")

        avg_embedding = self.recognizer.average_embeddings(embeddings)
        embedding_path = self._save_embedding_file(roll_no, avg_embedding)

        try:
            student_id = self.db.enroll_student(
                name=name.strip(),
                roll_no=roll_no.strip(),
                embedding_path=embedding_path,
                embedding=avg_embedding if self.encryption_key is not None else None,
                encryption_key=self.encryption_key,
                course=primary_course,
                courses=enrolled_courses,
                image_paths=image_paths_to_record or [],
                consent_given=consent_given,
            )
        except Exception:
            if os.path.exists(embedding_path):
                os.remove(embedding_path)
            raise

        self._embeddings[student_id] = {
            "id": student_id,
            "name": name.strip(),
            "roll_no": roll_no.strip(),
            "course": primary_course,
            "courses": enrolled_courses,
            "embedding": avg_embedding,
        }
        return student_id

    def update_student_courses(
        self, student_id: int, courses: Sequence[str]
    ) -> Optional[Dict[str, Any]]:
        """Update a student's enrolled courses in DB and refresh the in-memory cache."""
        updated = self.db.update_student_courses(student_id=student_id, courses=courses)
        if updated is None:
            return None
        if student_id in self._embeddings:
            self._embeddings[student_id]["course"] = updated["course"]
            self._embeddings[student_id]["courses"] = list(updated["courses"])
        else:
            self.refresh_database()
        return updated

    def remove_student(self, student_id: int) -> Optional[Dict[str, Any]]:
        deleted = self.db.delete_student(student_id)
        self._embeddings.pop(student_id, None)
        return deleted

    def get_all_embeddings(self) -> Dict[int, Dict[str, Any]]:
        return dict(self._embeddings)

    def get_embeddings_for_course(self, course: str) -> Dict[int, Dict[str, Any]]:
        """Return only active student embeddings enrolled in ``course``."""
        target = str(course or "").strip().lower()
        if not target:
            return {}
        return {
            sid: entry
            for sid, entry in self._embeddings.items()
            if any(c.lower() == target for c in _entry_enrolled_courses(entry))
        }

    def refresh_database(self) -> Dict[int, Dict[str, Any]]:
        """Reload and decrypt all active student embeddings from database / disk."""
        gallery = self.db.get_all_student_embeddings(encryption_key=self.encryption_key)
        self._embeddings = gallery
        logger.info("Loaded %d decrypted student embedding(s) into memory", len(gallery))
        return dict(self._embeddings)
