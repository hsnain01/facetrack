"""Face detection, alignment, and visualization utilities.

Provides :class:`FaceDetector` supporting:
1. MediaPipe Tasks ``FaceDetector`` (``blaze_face_short_range.tflite``, MediaPipe >= 0.10.20 / 1.x)
   and legacy ``mediapipe.solutions.face_detection``.
2. InsightFace SCRFD (``buffalo_sc`` / ``buffalo_l``) for robust multi-face, small-face,
   and occlusion-tolerant detection in classroom scenes.
3. OpenCV Haar Cascade frontal face detector as an automatic zero-dependency fallback.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover
    mp = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

BBox = Tuple[int, int, int, int]
Point = Tuple[int, int]
Detection = Dict[str, Any]

_MEDIAPIPE_KEYPOINT_NAMES: Tuple[str, ...] = (
    "right_eye",
    "left_eye",
    "nose_tip",
    "mouth_center",
    "right_ear_tragion",
    "left_ear_tragion",
)

_DEFAULT_MP_DETECTOR_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "mediapipe",
    "blaze_face_short_range.tflite",
)


class FaceDetector:
    """Detect, align, and annotate faces in BGR video frames or images.

    Attributes:
        min_confidence: Minimum detection confidence score in ``[0.0, 1.0]``.
        backend: Active detection backend (``"mediapipe"``, ``"mediapipe_tasks"``,
            ``"insightface"``, or ``"haar"``).
    """

    def __init__(
        self,
        min_confidence: float = 0.65,
        backend: str = "auto",
        model_path: Optional[str] = None,
        insightface_app: Any = None,
    ) -> None:
        """Initialize the face detector.

        Args:
            min_confidence: Minimum confidence threshold for accepting a detected face.
            backend: Preferred backend: ``"auto"``, ``"mediapipe"``, ``"insightface"``,
                or ``"haar"``.
            model_path: Optional path to MediaPipe ``blaze_face_short_range.tflite``.
            insightface_app: Optional preloaded InsightFace ``FaceAnalysis`` instance.
        """
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError(
                f"min_confidence must be between 0.0 and 1.0, got {min_confidence}"
            )

        self.min_confidence: float = float(min_confidence)
        self._mp_detector: Any = None
        self._mp_tasks_detector: Any = None
        self._insightface_app: Any = insightface_app
        self._haar_cascade: Optional[cv2.CascadeClassifier] = None
        self._model_path = model_path or _DEFAULT_MP_DETECTOR_PATH
        self.backend: str = ""

        req = backend.strip().lower()
        if req not in ("auto", "mediapipe", "insightface", "haar"):
            raise ValueError(
                f"Unsupported backend {backend!r}. Use 'auto', 'mediapipe', 'insightface', or 'haar'."
            )

        if req == "haar":
            self._init_haar_cascade()
            self.backend = "haar"
        elif req == "insightface":
            if self._init_insightface():
                self.backend = "insightface"
            elif self._init_mediapipe_tasks() or self._init_mediapipe_legacy():
                self.backend = "mediapipe"
            else:
                self._init_haar_cascade()
                self.backend = "haar"
        elif req == "mediapipe":
            if self._init_mediapipe_tasks() or self._init_mediapipe_legacy():
                self.backend = "mediapipe"
            elif self._init_insightface():
                self.backend = "insightface"
            else:
                self._init_haar_cascade()
                self.backend = "haar"
        else:  # auto: prefer InsightFace SCRFD when shared app is loaded (5-pt kps for ArcFace norm_crop)
            if self._insightface_app is not None:
                self.backend = "insightface"
                self._init_mediapipe_tasks() or self._init_mediapipe_legacy()
            elif self._init_mediapipe_tasks() or self._init_mediapipe_legacy():
                self.backend = "mediapipe"
            elif self._init_insightface():
                self.backend = "insightface"
            else:
                self._init_haar_cascade()
                self.backend = "haar"

        logger.info(
            "FaceDetector initialized with backend=%s (min_confidence=%.2f)",
            self.backend,
            self.min_confidence,
        )

    def _init_mediapipe_tasks(self) -> bool:
        """Initialize MediaPipe Tasks FaceDetector if tflite model exists."""
        if mp is None or not hasattr(mp, "tasks"):
            return False
        if not os.path.exists(self._model_path):
            logger.debug("MediaPipe Tasks detector model not found at %s", self._model_path)
            return False

        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.FaceDetectorOptions(
                base_options=mp_python.BaseOptions(model_asset_path=self._model_path),
                min_detection_confidence=self.min_confidence,
            )
            self._mp_tasks_detector = vision.FaceDetector.create_from_options(options)
            return True
        except Exception as exc:
            logger.warning("Failed to initialize MediaPipe Tasks FaceDetector: %s", exc)
            self._mp_tasks_detector = None
            return False

    def _init_mediapipe_legacy(self) -> bool:
        """Attempt to initialize legacy MediaPipe solutions.face_detection."""
        if mp is None:
            return False
        try:
            solutions = getattr(mp, "solutions", None)
            face_detection_mod = (
                getattr(solutions, "face_detection", None)
                if solutions is not None
                else None
            )
            if face_detection_mod is None:
                return False

            self._mp_detector = face_detection_mod.FaceDetection(
                model_selection=0,
                min_detection_confidence=self.min_confidence,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to initialize legacy MediaPipe FaceDetection: %s", exc)
            self._mp_detector = None
            return False

    def _init_insightface(self) -> bool:
        """Use provided or lazily loaded InsightFace SCRFD detector."""
        if self._insightface_app is not None:
            return True
        try:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(
                name="buffalo_sc",
                allowed_modules=["detection"],
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=self.min_confidence)
            self._insightface_app = app
            return True
        except Exception as exc:
            logger.debug("InsightFace detector initialization unavailable: %s", exc)
            return False

    def _init_haar_cascade(self) -> None:
        """Initialize OpenCV Haar Cascade frontal face detector."""
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            raise RuntimeError(
                f"Failed to load OpenCV Haar Cascade classifier from: {cascade_path}"
            )
        self._haar_cascade = cascade

    @staticmethod
    def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
        """Normalize input frame to a contiguous 3-channel uint8 BGR image."""
        if frame.ndim == 2:
            bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 3:
            bgr = frame
        else:
            raise ValueError(
                f"Unsupported frame shape {frame.shape}; expected (H, W) or (H, W, 3/4)."
            )

        if bgr.dtype != np.uint8:
            bgr = np.clip(bgr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(bgr)

    @staticmethod
    def _clamp_bbox(
        x: int, y: int, w: int, h: int, frame_w: int, frame_h: int
    ) -> Optional[BBox]:
        """Clamp bounding box coordinates to image dimensions."""
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(frame_w, x + w)
        y2 = min(frame_h, y + h)
        clamped_w = x2 - x1
        clamped_h = y2 - y1
        if clamped_w <= 0 or clamped_h <= 0:
            return None
        return (int(x1), int(y1), int(clamped_w), int(clamped_h))

    def detect_faces(self, frame: np.ndarray) -> List[Detection]:
        """Detect faces in a BGR image frame.

        Returns:
            List of detection dictionaries sorted by confidence descending.
            Each dictionary contains ``bbox`` ``(x, y, w, h)``, ``confidence``,
            ``landmarks``, and optionally ``kps`` (5-point numpy array for alignment).
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            logger.warning("detect_faces received an empty or invalid frame.")
            return []

        try:
            bgr_frame = self._ensure_bgr(frame)
        except ValueError as exc:
            logger.error("Invalid frame passed to detect_faces: %s", exc)
            return []

        if self.backend == "mediapipe":
            try:
                if self._mp_tasks_detector is not None:
                    detections = self._detect_mediapipe_tasks(bgr_frame)
                elif self._mp_detector is not None:
                    detections = self._detect_mediapipe_legacy(bgr_frame)
                else:
                    detections = []

                # If BlazeFace missed small/distant faces and InsightFace SCRFD is attached, try it
                if not detections and self._insightface_app is not None:
                    detections = self._detect_insightface(bgr_frame)
                return detections
            except Exception as exc:
                logger.warning("MediaPipe inference failed (%s); falling back.", exc)
                if self._insightface_app is not None:
                    self.backend = "insightface"
                    return self._detect_insightface(bgr_frame)
                if self._haar_cascade is None:
                    self._init_haar_cascade()
                self.backend = "haar"

        if self.backend == "insightface" and self._insightface_app is not None:
            try:
                detections = self._detect_insightface(bgr_frame)
                if not detections:
                    if self._mp_tasks_detector is not None:
                        detections = self._detect_mediapipe_tasks(bgr_frame)
                    elif self._mp_detector is not None:
                        detections = self._detect_mediapipe_legacy(bgr_frame)
                return detections
            except Exception as exc:
                logger.warning("InsightFace detection failed (%s); falling back to Haar.", exc)
                if self._haar_cascade is None:
                    self._init_haar_cascade()
                self.backend = "haar"

        return self._detect_haar(bgr_frame)

    def _detect_mediapipe_tasks(self, bgr_frame: np.ndarray) -> List[Detection]:
        """Run MediaPipe Tasks FaceDetector on a BGR frame."""
        frame_h, frame_w = bgr_frame.shape[:2]
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._mp_tasks_detector.detect(mp_image)

        detections: List[Detection] = []
        if not result or not result.detections:
            return detections

        for det in result.detections:
            score = float(det.categories[0].score) if det.categories else 0.0
            if score < self.min_confidence:
                continue

            bbox_obj = det.bounding_box
            clamped = self._clamp_bbox(
                int(bbox_obj.origin_x),
                int(bbox_obj.origin_y),
                int(bbox_obj.width),
                int(bbox_obj.height),
                frame_w,
                frame_h,
            )
            if clamped is None:
                continue

            landmarks: Dict[str, Point] = {}
            if getattr(det, "keypoints", None):
                for idx, kp in enumerate(det.keypoints):
                    name = (
                        _MEDIAPIPE_KEYPOINT_NAMES[idx]
                        if idx < len(_MEDIAPIPE_KEYPOINT_NAMES)
                        else f"landmark_{idx}"
                    )
                    lx = int(np.clip(round(kp.x * frame_w), 0, frame_w - 1))
                    ly = int(np.clip(round(kp.y * frame_h), 0, frame_h - 1))
                    landmarks[name] = (lx, ly)

            detections.append(
                {
                    "bbox": clamped,
                    "confidence": float(np.clip(score, 0.0, 1.0)),
                    "landmarks": landmarks,
                }
            )

        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return detections

    def _detect_mediapipe_legacy(self, bgr_frame: np.ndarray) -> List[Detection]:
        """Run legacy MediaPipe FaceDetection on a BGR frame."""
        frame_h, frame_w = bgr_frame.shape[:2]
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self._mp_detector.process(rgb_frame)

        detections: List[Detection] = []
        if not results or not results.detections:
            return detections

        for det in results.detections:
            score = float(det.score[0]) if det.score else 0.0
            if score < self.min_confidence:
                continue

            rel_box = det.location_data.relative_bounding_box
            clamped = self._clamp_bbox(
                int(round(rel_box.xmin * frame_w)),
                int(round(rel_box.ymin * frame_h)),
                int(round(rel_box.width * frame_w)),
                int(round(rel_box.height * frame_h)),
                frame_w,
                frame_h,
            )
            if clamped is None:
                continue

            landmarks: Dict[str, Point] = {}
            for idx, kp in enumerate(det.location_data.relative_keypoints):
                name = (
                    _MEDIAPIPE_KEYPOINT_NAMES[idx]
                    if idx < len(_MEDIAPIPE_KEYPOINT_NAMES)
                    else f"landmark_{idx}"
                )
                lx = int(np.clip(round(kp.x * frame_w), 0, frame_w - 1))
                ly = int(np.clip(round(kp.y * frame_h), 0, frame_h - 1))
                landmarks[name] = (lx, ly)

            detections.append(
                {
                    "bbox": clamped,
                    "confidence": float(np.clip(score, 0.0, 1.0)),
                    "landmarks": landmarks,
                }
            )

        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return detections

    def _detect_insightface(self, bgr_frame: np.ndarray) -> List[Detection]:
        """Run InsightFace SCRFD face detector (supports multi-face & small faces)."""
        frame_h, frame_w = bgr_frame.shape[:2]
        det_model = getattr(self._insightface_app, "models", {}).get("detection")
        if det_model is not None and hasattr(det_model, "detect"):
            pad = 0
            work_frame = bgr_frame
            bboxes, kpss = det_model.detect(work_frame, max_num=0, metric="default")
            if len(bboxes) == 0 and min(frame_h, frame_w) <= 220:
                pad = max(48, min(frame_h, frame_w) // 2)
                work_frame = cv2.copyMakeBorder(
                    bgr_frame, pad, pad, pad, pad, borderType=cv2.BORDER_REPLICATE
                )
                bboxes, kpss = det_model.detect(work_frame, max_num=0, metric="default")

            detections: List[Detection] = []
            for idx in range(len(bboxes)):
                x1, y1, x2, y2, score = bboxes[idx]
                x1 -= pad
                y1 -= pad
                x2 -= pad
                y2 -= pad
                score_f = float(score)
                if score_f < self.min_confidence:
                    continue
                clamped = self._clamp_bbox(
                    int(round(x1)),
                    int(round(y1)),
                    int(round(x2 - x1)),
                    int(round(y2 - y1)),
                    frame_w,
                    frame_h,
                )
                if clamped is None:
                    continue
                landmarks: Dict[str, Point] = {}
                kps = None
                if kpss is not None and idx < len(kpss):
                    kps = np.asarray(kpss[idx], dtype=np.float32).copy()
                    if pad > 0:
                        kps[:, 0] -= float(pad)
                        kps[:, 1] -= float(pad)
                    # SCRFD 5-point order: left_eye, right_eye, nose, mouth_left, mouth_right
                    names = ("left_eye", "right_eye", "nose_tip", "mouth_left", "mouth_right")
                    for name, pt in zip(names, kps):
                        landmarks[name] = (
                            int(np.clip(round(pt[0]), 0, frame_w - 1)),
                            int(np.clip(round(pt[1]), 0, frame_h - 1)),
                        )
                detections.append(
                    {
                        "bbox": clamped,
                        "confidence": float(np.clip(score_f, 0.0, 1.0)),
                        "landmarks": landmarks,
                        "kps": kps,
                    }
                )
            detections.sort(key=lambda item: item["confidence"], reverse=True)
            return detections

        # Fallback to full FaceAnalysis.get
        faces = self._insightface_app.get(bgr_frame)
        detections = []
        for f in faces:
            score_f = float(getattr(f, "det_score", 0.0))
            if score_f < self.min_confidence:
                continue
            x1, y1, x2, y2 = f.bbox
            clamped = self._clamp_bbox(
                int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1)), frame_w, frame_h
            )
            if clamped is None:
                continue
            kps = getattr(f, "kps", None)
            landmarks = {}
            if kps is not None:
                names = ("left_eye", "right_eye", "nose_tip", "mouth_left", "mouth_right")
                for name, pt in zip(names, kps):
                    landmarks[name] = (int(round(pt[0])), int(round(pt[1])))
            detections.append(
                {
                    "bbox": clamped,
                    "confidence": float(np.clip(score_f, 0.0, 1.0)),
                    "landmarks": landmarks,
                    "kps": np.asarray(kps, dtype=np.float32) if kps is not None else None,
                    "embedding": getattr(f, "normed_embedding", None),
                }
            )
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return detections

    def _detect_haar(self, bgr_frame: np.ndarray) -> List[Detection]:
        """Run OpenCV Haar Cascade face detection on a BGR frame."""
        if self._haar_cascade is None:
            self._init_haar_cascade()
        assert self._haar_cascade is not None

        frame_h, frame_w = bgr_frame.shape[:2]
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        detections: List[Detection] = []
        try:
            rects, _reject_levels, level_weights = self._haar_cascade.detectMultiScale3(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                outputRejectLevels=True,
            )
            weights = (
                np.asarray(level_weights, dtype=np.float64).ravel()
                if len(rects) > 0
                else np.empty(0, dtype=np.float64)
            )
        except cv2.error:
            rects = self._haar_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )
            weights = np.full(len(rects), 2.0, dtype=np.float64)

        for idx, (x, y, w, h) in enumerate(rects):
            clamped = self._clamp_bbox(int(x), int(y), int(w), int(h), frame_w, frame_h)
            if clamped is None:
                continue

            raw_weight = float(weights[idx]) if idx < len(weights) else 2.0
            confidence = 1.0 / (1.0 + math.exp(-0.5 * (raw_weight + 2.0)))
            if confidence < self.min_confidence:
                continue

            detections.append(
                {
                    "bbox": clamped,
                    "confidence": float(np.clip(confidence, 0.0, 1.0)),
                    "landmarks": {},
                }
            )

        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return detections

    def align_face(
        self,
        frame: np.ndarray,
        bbox: BBox,
        target_size: Tuple[int, int] = (112, 112),
        landmarks: Optional[Dict[str, Point]] = None,
        kps: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Crop, align (5-point ArcFace similarity transform or eye rotation), and resize."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Cannot align face from an empty or invalid frame.")

        target_w, target_h = int(target_size[0]), int(target_size[1])
        if target_w <= 0 or target_h <= 0:
            raise ValueError(f"target_size must be positive, got {target_size}")

        bgr_frame = self._ensure_bgr(frame)
        frame_h, frame_w = bgr_frame.shape[:2]

        # If 5-point keypoints are available and target is square, use InsightFace ArcFace alignment
        if kps is not None and target_w == target_h:
            try:
                from insightface.utils import face_align

                aligned = face_align.norm_crop(
                    bgr_frame, np.asarray(kps, dtype=np.float32), image_size=target_w
                )
                if aligned is not None and aligned.size > 0:
                    return np.ascontiguousarray(aligned)
            except Exception as exc:
                logger.debug("norm_crop alignment fallback: %s", exc)

        x, y, w, h = (int(v) for v in bbox)
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid bbox dimensions (w={w}, h={h}).")

        working_frame = bgr_frame
        if landmarks and "left_eye" in landmarks and "right_eye" in landmarks:
            rx, ry = landmarks["right_eye"]
            lx, ly = landmarks["left_eye"]
            if lx < rx:
                # Swap so angle calculation handles either image/anatomical left-right convention
                rx, ry, lx, ly = lx, ly, rx, ry
            dx = float(lx - rx)
            dy = float(ly - ry)
            if abs(dx) > 1e-3 or abs(dy) > 1e-3:
                angle_deg = math.degrees(math.atan2(dy, dx))
                eye_center = ((rx + lx) / 2.0, (ry + ly) / 2.0)
                rot_mat = cv2.getRotationMatrix2D(eye_center, angle_deg, 1.0)
                working_frame = cv2.warpAffine(
                    bgr_frame,
                    rot_mat,
                    (frame_w, frame_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )

        side = max(w, h)
        cx = x + w / 2.0
        cy = y + h / 2.0
        x1 = int(round(cx - side / 2.0))
        y1 = int(round(cy - side / 2.0))
        x2 = x1 + side
        y2 = y1 + side

        if x2 <= 0 or y2 <= 0 or x1 >= frame_w or y1 >= frame_h:
            raise ValueError(
                f"Bounding box {bbox} lies completely outside frame {(frame_w, frame_h)}."
            )

        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - frame_w)
        pad_bottom = max(0, y2 - frame_h)

        face_crop = working_frame[max(0, y1):min(frame_h, y2), max(0, x1):min(frame_w, x2)]
        if pad_left or pad_top or pad_right or pad_bottom:
            face_crop = cv2.copyMakeBorder(
                face_crop,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                borderType=cv2.BORDER_REPLICATE,
            )

        if face_crop.size == 0:
            raise ValueError(f"Extracted empty crop for bbox {bbox}.")

        interpolation = (
            cv2.INTER_AREA
            if (face_crop.shape[1] > target_w or face_crop.shape[0] > target_h)
            else cv2.INTER_LINEAR
        )
        aligned = cv2.resize(face_crop, (target_w, target_h), interpolation=interpolation)
        return np.ascontiguousarray(aligned)

    def draw_detections(
        self, frame: np.ndarray, detections: List[Detection]
    ) -> np.ndarray:
        """Render bounding boxes, labels/confidence scores, and landmarks onto a copy."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Cannot draw detections on an empty or invalid frame.")

        annotated = self._ensure_bgr(frame).copy()
        if not detections:
            return annotated

        for det in detections:
            bbox = det.get("bbox")
            if not bbox or len(bbox) != 4:
                continue

            x, y, w, h = (int(v) for v in bbox)
            confidence = float(det.get("confidence", 0.0))
            status = det.get("status", "")
            custom_label = det.get("label")

            if status == "present" or status == "duplicate":
                box_color = (34, 197, 94)      # green (BGR)
            elif status == "flagged":
                box_color = (22, 115, 249)     # orange (BGR)
            elif status in {"rejected", "unknown", "not_enrolled"}:
                box_color = (68, 68, 239)      # red (BGR)
            else:
                box_color = (0, 220, 100)

            cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2)

            label = custom_label or f"{confidence * 100:.1f}%"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            label_y1 = max(0, y - text_h - baseline - 6)
            label_y2 = max(text_h + baseline + 6, y)
            cv2.rectangle(
                annotated,
                (x, label_y1),
                (x + text_w + 8, label_y2),
                box_color,
                cv2.FILLED,
            )
            cv2.putText(
                annotated,
                label,
                (x + 4, label_y2 - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            landmarks = det.get("landmarks") or {}
            for point in landmarks.values():
                if len(point) == 2:
                    px, py = int(point[0]), int(point[1])
                    cv2.circle(annotated, (px, py), 2, (0, 165, 255), cv2.FILLED)

        return annotated

    def close(self) -> None:
        """Release underlying detector resources."""
        if self._mp_detector is not None:
            try:
                self._mp_detector.close()
            except Exception:
                pass
            finally:
                self._mp_detector = None
        if self._mp_tasks_detector is not None:
            try:
                self._mp_tasks_detector.close()
            except Exception:
                pass
            finally:
                self._mp_tasks_detector = None

    def __del__(self) -> None:
        self.close()
