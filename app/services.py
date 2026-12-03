"""Application service layer orchestrating the real detection, recognition, liveness, and encrypted DB pipeline."""

from __future__ import annotations

import base64
import io
import logging
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from utils.database import AttendanceDB, normalize_course_list
from utils.enrollment import EnrollmentManager
from utils.face_detector import FaceDetector
from utils.face_recognizer import FaceRecognizer
from utils.liveness_detector import LivenessChecker

logger = logging.getLogger(__name__)


def decode_image_bytes_to_bgr(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes (with EXIF orientation handling) into BGR numpy array."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.asarray(img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def encode_bgr_to_base64_jpeg(bgr_image: np.ndarray, quality: int = 85) -> str:
    """Encode a BGR numpy image to a base64 JPEG data URL."""
    ok, buf = cv2.imencode(".jpg", bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class AttendancePipeline:
    """End-to-end attendance processing service powered by utils/ ML and privacy modules."""

    def __init__(
        self,
        db: AttendanceDB,
        detector: FaceDetector,
        recognizer: FaceRecognizer,
        liveness_checker: LivenessChecker,
        enrollment_manager: EnrollmentManager,
        flagged_folder: str,
        accept_threshold: float = 0.45,
        flag_threshold: float = 0.35,
        liveness_threshold: float = 0.55,
        min_margin: float = 0.06,
    ) -> None:
        self.db = db
        self.detector = detector
        self.recognizer = recognizer
        self.liveness_checker = liveness_checker
        self.enrollment_manager = enrollment_manager
        self.flagged_folder = flagged_folder
        self.accept_threshold = float(accept_threshold)
        self.flag_threshold = float(flag_threshold)
        self.liveness_threshold = float(liveness_threshold)
        self.min_margin = float(min_margin)
        os.makedirs(self.flagged_folder, exist_ok=True)

    def _save_flagged_crop(self, crop_bgr: np.ndarray) -> str:
        """Save a cropped face thumbnail for admin review; returns web-relative path."""
        filename = f"flag_{uuid.uuid4().hex[:12]}.jpg"
        abs_path = os.path.join(self.flagged_folder, filename)
        cv2.imwrite(abs_path, crop_bgr)
        return abs_path

    def enroll_from_bytes(
        self,
        name: str,
        roll_no: str,
        course: str,
        images_bytes: Sequence[bytes],
        consent_given: bool,
        keep_raw_images: bool = False,
        enrollment_folder: Optional[str] = None,
        courses: Optional[Sequence[str]] = None,
    ) -> Tuple[int, int]:
        """Decode uploaded/captured frames, enroll student, and return (student_id, valid_frames_used)."""
        frames: List[np.ndarray] = []
        saved_paths: List[str] = []

        for idx, raw in enumerate(images_bytes):
            try:
                bgr = decode_image_bytes_to_bgr(raw)
                frames.append(bgr)
                if keep_raw_images and enrollment_folder:
                    safe_roll = EnrollmentManager._sanitize_roll_no(roll_no)
                    s_dir = os.path.join(enrollment_folder, safe_roll)
                    os.makedirs(s_dir, exist_ok=True)
                    p = os.path.join(s_dir, f"{safe_roll}_{idx}_{uuid.uuid4().hex[:6]}.jpg")
                    cv2.imwrite(p, bgr)
                    saved_paths.append(p)
            except Exception as exc:
                logger.warning("Skipping unreadable enrollment image #%d: %s", idx + 1, exc)

        if not frames:
            raise ValueError("No valid images could be decoded.")

        try:
            student_id = self.enrollment_manager.enroll_from_images(
                name=name,
                roll_no=roll_no,
                image_sources=frames,
                course=course,
                courses=courses,
                consent_given=consent_given,
                image_paths_to_record=saved_paths,
            )
            return student_id, len(frames)
        except Exception:
            for p in saved_paths:
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            raise

    @staticmethod
    def _entry_enrolled_courses(entry: Dict[str, Any]) -> List[str]:
        return normalize_course_list(
            courses=entry.get("courses"),
            primary_course=entry.get("course"),
        )

    @classmethod
    def _partition_gallery_by_course(
        cls,
        all_gallery: Dict[int, Dict[str, Any]],
        target_course: str,
    ) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]]]:
        """Split active biometric gallery into students enrolled in ``target_course`` vs others."""
        target_norm = str(target_course or "").strip().lower()
        course_gallery: Dict[int, Dict[str, Any]] = {}
        other_gallery: Dict[int, Dict[str, Any]] = {}
        for sid, entry in all_gallery.items():
            enrolled = cls._entry_enrolled_courses(entry)
            if target_norm and any(c.lower() == target_norm for c in enrolled):
                course_gallery[sid] = entry
            else:
                other_gallery[sid] = entry
        return course_gallery, other_gallery

    def _identify_for_course(
        self,
        embedding: np.ndarray,
        course_gallery: Dict[int, Dict[str, Any]],
        other_gallery: Dict[int, Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], str, List[str]]:
        """Evaluate identity strictly against ``course_gallery`` first, checking ``other_gallery`` only to reject unenrolled students cleanly."""
        course_rec = self.recognizer.identify_with_policy(
            embedding=embedding,
            database=course_gallery,
            accept_threshold=self.accept_threshold,
            flag_threshold=self.flag_threshold,
            metric="cosine",
            min_margin=self.min_margin,
        )
        other_rec = (
            self.recognizer.identify_with_policy(
                embedding=embedding,
                database=other_gallery,
                accept_threshold=self.accept_threshold,
                flag_threshold=self.flag_threshold,
                metric="cosine",
                min_margin=self.min_margin,
            )
            if other_gallery
            else None
        )

        if course_rec["decision"] == "accept":
            if (
                other_rec is not None
                and other_rec["decision"] == "accept"
                and (float(other_rec["confidence"]) - float(course_rec["confidence"])) >= self.min_margin
            ):
                other_entry = other_gallery.get(other_rec["student_id"], {})
                return other_rec, "not_enrolled", self._entry_enrolled_courses(other_entry)
            return course_rec, "enrolled", []

        if course_rec["decision"] == "flag":
            if (
                other_rec is not None
                and other_rec["decision"] == "accept"
                and float(other_rec["confidence"]) > float(course_rec["confidence"])
            ):
                other_entry = other_gallery.get(other_rec["student_id"], {})
                return other_rec, "not_enrolled", self._entry_enrolled_courses(other_entry)
            return course_rec, "enrolled", []

        if other_rec is not None and other_rec["decision"] == "accept":
            other_entry = other_gallery.get(other_rec["student_id"], {})
            return other_rec, "not_enrolled", self._entry_enrolled_courses(other_entry)

        return course_rec, "unknown", []

    def process_attendance_frames(
        self,
        frames_bytes: Sequence[bytes],
        course: str,
        liveness_strategy: str = "combined",
    ) -> Dict[str, Any]:
        """Detect ALL faces in frame, verify enrollment in ``course``, check liveness, and mark attendance.

        Supports:
        - Single uploaded image (including multi-face classroom photos): runs Texture PAD.
        - Multi-frame webcam burst (2+ frames): runs combined LBP Texture + EAR Blink PAD.
        """
        t_start = time.perf_counter()
        target_course = str(course or "").strip()
        frames_bgr: List[np.ndarray] = []
        for raw in frames_bytes:
            try:
                frames_bgr.append(decode_image_bytes_to_bgr(raw))
            except Exception:
                continue

        if not frames_bgr:
            return {
                "success": False,
                "error": "Could not decode submitted image(s).",
                "faces": [],
                "annotated_image": "",
                "latency_ms": 0.0,
            }

        # Use middle/last frame for primary face detection (best focus in webcam burst)
        primary_frame = frames_bgr[-1]
        detections = self.detector.detect_faces(primary_frame)

        # If MediaPipe short-range missed small faces in a group photo and InsightFace is loaded, retry with SCRFD
        if not detections and self.recognizer.face_app is not None and self.detector.backend != "insightface":
            try:
                scrfd_detector = FaceDetector(
                    min_confidence=self.detector.min_confidence,
                    backend="insightface",
                    insightface_app=self.recognizer.face_app,
                )
                detections = scrfd_detector.detect_faces(primary_frame)
            except Exception:
                pass

        if not detections:
            return {
                "success": False,
                "error": "No faces detected in the frame. Ensure clear lighting and face visibility.",
                "faces": [],
                "annotated_image": encode_bgr_to_base64_jpeg(primary_frame, quality=70),
                "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        all_gallery = self.enrollment_manager.get_all_embeddings()
        course_gallery, other_gallery = self._partition_gallery_by_course(all_gallery, target_course)
        face_results: List[Dict[str, Any]] = []
        annotated_dets: List[Dict[str, Any]] = []

        for idx, det in enumerate(detections):
            bbox = det["bbox"]
            x, y, w, h = bbox
            face_crop_raw = primary_frame[y : y + h, x : x + w]
            aligned_face = self.detector.align_face(
                primary_frame,
                bbox,
                target_size=(112, 112),
                landmarks=det.get("landmarks"),
                kps=det.get("kps"),
            )

            embedding = self.recognizer.get_embedding(aligned_face)
            rec, enrollment_status, enrolled_courses = self._identify_for_course(
                embedding=embedding,
                course_gallery=course_gallery,
                other_gallery=other_gallery,
            )

            # Liveness check: Texture on face crop + Blink EAR across frames_history (when >=2 frames)
            frames_history = frames_bgr if len(frames_bgr) >= 2 else None
            live_res = self.liveness_checker.check(
                face_image=face_crop_raw if face_crop_raw.size > 0 else aligned_face,
                frames_history=frames_history,
                strategy=liveness_strategy,
            )

            is_live = bool(live_res["is_live"])
            liveness_score = float(live_res["confidence"])
            liveness_method = str(live_res["method_used"])
            blink_info = live_res.get("blink_result") or {}
            tex_info = live_res.get("texture_result") or {}

            rec_decision = rec["decision"]
            confidence = float(rec["confidence"])
            student_id = rec["student_id"]
            student_name = rec["name"]
            roll_no = rec["roll_no"]

            reasons: List[str] = []
            if enrollment_status == "not_enrolled":
                enrolled_str = ", ".join(enrolled_courses) if enrolled_courses else "none"
                reasons.append(
                    f"Not enrolled in {target_course} (enrolled in: {enrolled_str})"
                )
            elif rec_decision == "reject":
                if not course_gallery:
                    reasons.append(f"No students are enrolled in {target_course}")
                else:
                    reasons.append(
                        f"Unknown face for {target_course} (similarity {confidence * 100:.1f}% < {self.flag_threshold * 100:.0f}%)"
                    )
            elif rec.get("ambiguous"):
                runner_up = rec.get("second_best_name") or "another student"
                runner_score = float(rec.get("second_best_score") or 0.0) * 100.0
                reasons.append(
                    f"Ambiguous match ({student_name} {confidence * 100:.1f}% vs {runner_up} {runner_score:.1f}%)"
                )
            elif rec_decision == "flag":
                reasons.append(f"Low confidence ({confidence * 100:.1f}% in borderline range)")

            if enrollment_status != "not_enrolled" and not is_live:
                reasons.append(
                    f"Liveness failed ({liveness_score * 100:.1f}%, {liveness_method})"
                )

            if enrollment_status == "not_enrolled":
                final_status = "not_enrolled"
                flagged = False
                marked_in_db = False
                duplicate_skipped = False
                box_label = f"Not Enrolled ({student_name})"
                self.db.log_access(
                    action="NOT_ENROLLED_REJECTED",
                    details=(
                        f"student_id={student_id}, name={student_name}, roll_no={roll_no}, "
                        f"course={target_course}, enrolled_in={' | '.join(enrolled_courses) or 'none'}, "
                        f"best_sim={confidence:.3f}, live={liveness_score:.3f}"
                    ),
                )
            elif rec_decision == "reject":
                # Open-set unknown person rejection: NEVER force match to nearest identity
                final_status = "rejected"
                flagged = False
                marked_in_db = False
                duplicate_skipped = False
                box_label = f"Unknown ({confidence * 100:.0f}%)"
                self.db.log_access(
                    action="UNKNOWN_REJECTED",
                    details=f"course={target_course}, best_sim={confidence:.3f}, live={liveness_score:.3f}",
                )
            elif rec_decision == "accept" and is_live:
                final_status = "present"
                flagged = False
                inserted = self.db.mark_attendance(
                    student_id=student_id,
                    student_name=student_name,
                    roll_no=roll_no,
                    course=target_course,
                    confidence=confidence,
                    liveness_score=liveness_score,
                    liveness_method=liveness_method,
                    method=self.recognizer.model_type,
                    status="present",
                    flagged=False,
                    notes="Verified automatically",
                )
                marked_in_db = inserted
                duplicate_skipped = not inserted
                if duplicate_skipped:
                    final_status = "duplicate"
                    box_label = f"{student_name} (Already Marked)"
                else:
                    box_label = f"{student_name} ({confidence * 100:.0f}%)"
            else:
                # Flagged for teacher manual confirmation (low confidence OR spoof suspected)
                final_status = "flagged"
                flagged = True
                duplicate_skipped = False
                crop_path = self._save_flagged_crop(
                    face_crop_raw if face_crop_raw.size > 0 else aligned_face
                )
                marked_in_db = self.db.mark_attendance(
                    student_id=student_id,
                    student_name=student_name,
                    roll_no=roll_no,
                    course=target_course,
                    confidence=confidence,
                    liveness_score=liveness_score,
                    liveness_method=liveness_method,
                    method=self.recognizer.model_type,
                    status="flagged",
                    flagged=True,
                    image_path=crop_path,
                    notes="; ".join(reasons) or "Requires manual verification",
                )
                box_label = f"FLAG: {student_name} ({confidence * 100:.0f}%)"

            annotated_dets.append(
                {
                    "bbox": bbox,
                    "confidence": confidence,
                    "landmarks": det.get("landmarks", {}),
                    "status": final_status,
                    "label": box_label,
                }
            )
            face_results.append(
                {
                    "face_index": idx + 1,
                    "bbox": list(bbox),
                    "student_id": student_id,
                    "name": student_name,
                    "roll_no": roll_no,
                    "confidence": confidence,
                    "liveness_score": liveness_score,
                    "liveness_method": liveness_method,
                    "texture_score": tex_info.get("confidence"),
                    "lbp_score": tex_info.get("lbp_score"),
                    "freq_score": tex_info.get("freq_score"),
                    "blink_count": blink_info.get("blink_count"),
                    "is_live": is_live,
                    "status": final_status,
                    "flagged": flagged,
                    "duplicate_skipped": duplicate_skipped,
                    "marked": marked_in_db,
                    "enrolled_courses": enrolled_courses,
                    "notes": "; ".join(reasons) if reasons else "Verified automatically",
                }
            )

        annotated_img = self.detector.draw_detections(primary_frame, annotated_dets)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return {
            "success": True,
            "error": None,
            "course": target_course,
            "faces_detected": len(face_results),
            "faces": face_results,
            "annotated_image": encode_bgr_to_base64_jpeg(annotated_img, quality=70),
            "latency_ms": total_ms,
            "frames_analyzed": len(frames_bgr),
        }
