"""Liveness detection module for anti-spoofing in the face attendance system.

Provides two complementary anti-spoofing strategies and a unified checker:
1. :class:`TextureLivenessDetector`: Local Binary Pattern (LBP) micro-texture
   analysis combined with 2D FFT frequency-domain cues to detect print and
   screen artifacts.
2. :class:`BlinkDetector`: Eye Aspect Ratio (EAR) blink tracking using MediaPipe
   Tasks ``FaceLandmarker`` (478 landmarks + blink blendshapes), legacy
   ``mediapipe.solutions.face_mesh``, or OpenCV Eye Cascade fallback.
3. :class:`LivenessChecker`: Combines texture analysis (single-frame or baseline)
   and blink detection (multi-frame), with immediate rejection on high-confidence
   texture spoofs.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover
    mp = None  # type: ignore[assignment]

try:
    from skimage.feature import local_binary_pattern
except ImportError:  # pragma: no cover
    local_binary_pattern = None  # type: ignore[assignment]


logger = logging.getLogger(__name__)

_DEFAULT_FACE_LANDMARKER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "mediapipe",
    "face_landmarker.task",
)


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a 2D or 3D/4-channel image array to a 2D grayscale uint8 array."""
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            gray = image[:, :, 0]
        elif channels == 3:
            if cv2 is not None:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = (
                    0.114 * image[:, :, 0]
                    + 0.587 * image[:, :, 1]
                    + 0.299 * image[:, :, 2]
                )
        elif channels == 4:
            if cv2 is not None:
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            else:
                gray = (
                    0.114 * image[:, :, 0]
                    + 0.587 * image[:, :, 1]
                    + 0.299 * image[:, :, 2]
                )
        else:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        raise ValueError(f"Expected 2D or 3D image array, got {image.ndim}D")

    if np.issubdtype(gray.dtype, np.floating):
        max_val = float(np.max(gray)) if gray.size > 0 else 0.0
        if max_val <= 1.0:
            gray = gray * 255.0
        gray = np.clip(gray, 0.0, 255.0).astype(np.uint8)
    elif gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    return gray


def _to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a BGR, BGRA, or grayscale image array to a 3-channel RGB uint8 array."""
    if image.ndim == 2:
        if cv2 is not None:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            squeezed = image[:, :, 0]
            rgb = np.stack([squeezed, squeezed, squeezed], axis=-1)
        elif channels == 3:
            if cv2 is not None:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb = image[:, :, ::-1]
        elif channels == 4:
            if cv2 is not None:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            else:
                rgb = image[:, :, 2::-1]
        else:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        raise ValueError(f"Expected 2D or 3D image array, got {image.ndim}D")

    if np.issubdtype(rgb.dtype, np.floating):
        max_val = float(np.max(rgb)) if rgb.size > 0 else 0.0
        if max_val <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    elif rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(rgb)


def _resize_gray(gray: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Resize a 2D grayscale image to (width, height) using OpenCV or NumPy fallback."""
    target_w, target_h = target_size
    if gray.shape == (target_h, target_w):
        return gray

    if cv2 is not None:
        interp = (
            cv2.INTER_AREA
            if gray.shape[0] >= target_h and gray.shape[1] >= target_w
            else cv2.INTER_LINEAR
        )
        return cv2.resize(gray, (target_w, target_h), interpolation=interp)

    src_h, src_w = gray.shape
    y_coords = np.linspace(0, src_h - 1, target_h)
    x_coords = np.linspace(0, src_w - 1, target_w)
    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (y_coords - y0)[:, None]
    wx = (x_coords - x0)[None, :]

    top = (1.0 - wx) * gray[y0[:, None], x0[None, :]] + wx * gray[y0[:, None], x1[None, :]]
    bottom = (1.0 - wx) * gray[y1[:, None], x0[None, :]] + wx * gray[y1[:, None], x1[None, :]]
    resized = (1.0 - wy) * top + wy * bottom
    return np.clip(resized, 0.0, 255.0).astype(np.uint8)


class TextureLivenessDetector:
    """Anti-spoofing detector based on LBP micro-texture and 2D FFT frequency analysis.

    Real human faces captured directly by a camera retain fine skin micro-texture,
    natural edge gradients, and mid/high-frequency spatial detail, whereas printed
    photos and screen replays undergo low-pass filtering, halftone/moiré periodicity,
    and color-gamut flattening.
    """

    DEFAULT_TARGET_SIZE: Tuple[int, int] = (128, 128)

    def __init__(
        self,
        threshold: float = 0.55,
        radius: int = 1,
        n_points: int = 8,
        lbp_weight: float = 0.5,
        freq_weight: float = 0.5,
        high_freq_cutoff: float = 0.10,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")
        if radius < 1 or n_points < 4:
            raise ValueError("radius must be >= 1 and n_points must be >= 4")
        if lbp_weight < 0.0 or freq_weight < 0.0 or (lbp_weight + freq_weight) <= 0.0:
            raise ValueError("lbp_weight and freq_weight must be non-negative with positive sum")
        if not 0.0 < high_freq_cutoff < 0.5:
            raise ValueError(f"high_freq_cutoff must be in (0.0, 0.5), got {high_freq_cutoff}")

        self.threshold = float(threshold)
        self.radius = int(radius)
        self.n_points = int(n_points)
        total_w = float(lbp_weight + freq_weight)
        self.lbp_weight = float(lbp_weight) / total_w
        self.freq_weight = float(freq_weight) / total_w
        self.high_freq_cutoff = float(high_freq_cutoff)

    def _compute_lbp_score(self, gray: np.ndarray) -> float:
        """Extract uniform LBP histogram and compute a normalized texture score in [0, 1]."""
        if local_binary_pattern is None:
            raise ImportError(
                "scikit-image is required for LBP texture analysis. "
                "Install it with `pip install scikit-image`."
            )

        lbp = local_binary_pattern(
            gray, P=self.n_points, R=self.radius, method="uniform"
        )
        n_bins = self.n_points + 2
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
        hist_sum = float(np.sum(hist))
        if hist_sum <= 0.0:
            return 0.0

        prob = hist.astype(np.float64) / hist_sum
        nonzero = prob[prob > 0.0]
        entropy = float(-np.sum(nonzero * np.log2(nonzero)) / np.log2(n_bins))
        entropy = float(np.clip(entropy, 0.0, 1.0))

        # Penalize excessive flat-pattern dominance (bin 0 or non-uniform noisy spikes)
        lbp_var = float(np.var(lbp))
        var_score = float(1.0 - np.exp(-lbp_var / 5.0))

        # Edge-transition ratio (uniform codes 2..P-1 capture natural contours vs flat/noisy regions)
        contour_ratio = float(np.sum(prob[2 : self.n_points]))
        contour_score = float(np.clip(contour_ratio / 0.55, 0.0, 1.0))

        score = 0.4 * var_score + 0.35 * entropy + 0.25 * contour_score
        return float(np.clip(score, 0.0, 1.0))

    def _compute_freq_score(self, gray: np.ndarray) -> Tuple[float, float]:
        """Analyze 2D FFT power spectrum and return (freq_score, moire_penalty)."""
        h, w = gray.shape
        signal = gray.astype(np.float64)
        signal -= float(np.mean(signal))
        std = float(np.std(signal))
        if std < 1e-6:
            return 0.0, 0.0
        signal /= std

        window = np.outer(np.hanning(h), np.hanning(w))
        fshift = np.fft.fftshift(np.fft.fft2(signal * window))
        power = np.abs(fshift) ** 2

        cy, cx = h // 2, w // 2
        y_idx, x_idx = np.ogrid[:h, :w]
        dist = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)

        cutoff_radius = self.high_freq_cutoff * float(min(h, w))
        total_ac_energy = float(np.sum(power[dist > 1.0]))
        if total_ac_energy <= 1e-12:
            return 0.0, 0.0

        high_freq_energy = float(np.sum(power[dist >= cutoff_radius]))
        energy_ratio = high_freq_energy / total_ac_energy

        # Check for isolated periodic moire / halftone spectral spikes well above natural skin (~120-220)
        hf_power = power[dist >= cutoff_radius * 1.5]
        moire_penalty = 0.0
        if hf_power.size > 0:
            hf_mean = float(np.mean(hf_power))
            hf_max = float(np.max(hf_power))
            if hf_mean > 1e-12:
                peak_ratio = hf_max / hf_mean
                if peak_ratio > 350.0:
                    moire_penalty = float(np.clip((peak_ratio - 350.0) / 1200.0, 0.15, 0.55))

        freq_score = float(1.0 - np.exp(-energy_ratio / 0.06))
        return float(np.clip(freq_score, 0.0, 1.0)), moire_penalty

    def check(self, face_image: np.ndarray) -> Dict[str, Any]:
        """Evaluate whether a cropped face image is live based on texture and frequency."""
        default_result: Dict[str, Any] = {
            "is_live": False,
            "confidence": 0.0,
            "lbp_score": 0.0,
            "freq_score": 0.0,
        }

        if face_image is None or not isinstance(face_image, np.ndarray):
            logger.warning("TextureLivenessDetector.check received invalid or None face_image")
            return default_result
        if face_image.size == 0 or face_image.shape[0] < 8 or face_image.shape[1] < 8:
            logger.warning(
                "TextureLivenessDetector.check received empty or too-small face_image: shape=%s",
                getattr(face_image, "shape", None),
            )
            return default_result

        try:
            gray = _to_grayscale(face_image)
            gray_resized = _resize_gray(gray, self.DEFAULT_TARGET_SIZE)

            lbp_score = self._compute_lbp_score(gray_resized)
            freq_score, moire_penalty = self._compute_freq_score(gray_resized)

            confidence = (self.lbp_weight * lbp_score + self.freq_weight * freq_score) - moire_penalty
            confidence = float(np.clip(confidence, 0.0, 1.0))
            is_live = confidence >= self.threshold

            return {
                "is_live": bool(is_live),
                "confidence": round(confidence, 4),
                "lbp_score": round(lbp_score, 4),
                "freq_score": round(freq_score, 4),
            }
        except ImportError:
            raise
        except Exception as exc:
            logger.exception("Texture liveness check failed: %s", exc)
            return default_result


class BlinkDetector:
    """Anti-spoofing detector using Eye Aspect Ratio (EAR) blink detection.

    Backends supported automatically:
    1. MediaPipe Tasks ``FaceLandmarker`` (``models/mediapipe/face_landmarker.task``)
       with 478 landmarks and ``eyeBlinkLeft`` / ``eyeBlinkRight`` blendshapes.
    2. Legacy ``mediapipe.solutions.face_mesh``.
    3. OpenCV Haar Eye Cascade + local gradient ratio fallback.
    """

    LEFT_EYE_LANDMARKS: Tuple[int, ...] = (362, 385, 387, 263, 373, 380)
    RIGHT_EYE_LANDMARKS: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)

    def __init__(
        self,
        ear_threshold: float = 0.21,
        consec_frames: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: Optional[str] = None,
    ) -> None:
        if ear_threshold <= 0.0:
            raise ValueError(f"ear_threshold must be positive, got {ear_threshold}")
        if consec_frames < 1:
            raise ValueError(f"consec_frames must be >= 1, got {consec_frames}")

        self.ear_threshold = float(ear_threshold)
        self.consec_frames = int(consec_frames)
        self._closed_frame_counter: int = 0
        self._total_blinks: int = 0
        self._face_mesh: Any = None
        self._face_landmarker: Any = None
        self._eye_cascade: Any = None
        self.backend: str = "none"

        landmarker_path = model_path or _DEFAULT_FACE_LANDMARKER_PATH
        if self._init_tasks_landmarker(landmarker_path, min_detection_confidence):
            self.backend = "mediapipe_tasks"
        elif self._init_legacy_face_mesh(min_detection_confidence, min_tracking_confidence):
            self.backend = "mediapipe_solutions"
        elif self._init_haar_eye_fallback():
            self.backend = "haar_eye"

        logger.info("BlinkDetector initialized with backend=%s", self.backend)

    def _init_tasks_landmarker(self, model_path: str, min_conf: float) -> bool:
        """Initialize MediaPipe Tasks FaceLandmarker if model exists."""
        if mp is None or not hasattr(mp, "tasks") or not os.path.exists(model_path):
            return False
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                output_face_blendshapes=True,
                num_faces=1,
                min_face_detection_confidence=min_conf,
            )
            self._face_landmarker = vision.FaceLandmarker.create_from_options(options)
            return True
        except Exception as exc:
            logger.warning("Failed to initialize MediaPipe FaceLandmarker: %s", exc)
            self._face_landmarker = None
            return False

    def _init_legacy_face_mesh(self, min_det_conf: float, min_trk_conf: float) -> bool:
        """Initialize legacy MediaPipe FaceMesh if available."""
        if mp is None or not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
            return False
        try:
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=min_det_conf,
                min_tracking_confidence=min_trk_conf,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to initialize legacy FaceMesh: %s", exc)
            self._face_mesh = None
            return False

    def _init_haar_eye_fallback(self) -> bool:
        """Initialize OpenCV Haar Eye Cascade fallback."""
        if cv2 is None:
            return False
        cascade_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
        if not os.path.exists(cascade_path):
            cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if not cascade.empty():
            self._eye_cascade = cascade
            return True
        return False

    def reset(self) -> None:
        """Reset internal blink state counters."""
        self._closed_frame_counter = 0
        self._total_blinks = 0

    def close(self) -> None:
        """Release underlying landmark resources."""
        for attr in ("_face_mesh", "_face_landmarker"):
            obj = getattr(self, attr, None)
            if obj is not None:
                close_fn = getattr(obj, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                setattr(self, attr, None)

    def __enter__(self) -> BlinkDetector:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @staticmethod
    def _compute_ear(eye_points: np.ndarray) -> float:
        """Compute Eye Aspect Ratio: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)."""
        vertical_1 = float(np.linalg.norm(eye_points[1] - eye_points[5]))
        vertical_2 = float(np.linalg.norm(eye_points[2] - eye_points[4]))
        horizontal = float(np.linalg.norm(eye_points[0] - eye_points[3]))

        if horizontal < 1e-6:
            return 0.0
        return (vertical_1 + vertical_2) / (2.0 * horizontal)

    @staticmethod
    def _extract_eye_points(
        landmarks: Sequence[Any],
        indices: Tuple[int, ...],
        frame_width: int,
        frame_height: int,
    ) -> np.ndarray:
        """Extract 2D pixel coordinates for the given eye landmark indices."""
        coords = [
            (float(landmarks[idx].x) * frame_width, float(landmarks[idx].y) * frame_height)
            for idx in indices
        ]
        return np.asarray(coords, dtype=np.float64)

    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """Process a single video frame, compute EAR, and update blink state."""
        default_result: Dict[str, Any] = {
            "ear": 0.0,
            "blink_detected": False,
            "left_ear": 0.0,
            "right_ear": 0.0,
            "blendshape_blink": 0.0,
        }

        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            self._closed_frame_counter = 0
            return default_result

        try:
            height, width = frame.shape[:2]
            if height <= 0 or width <= 0:
                self._closed_frame_counter = 0
                return default_result

            left_ear = 0.0
            right_ear = 0.0
            blendshape_blink = 0.0

            if self._face_landmarker is not None:
                rgb_frame = _to_rgb(frame)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                results = self._face_landmarker.detect(mp_image)
                if not results or not results.face_landmarks:
                    self._closed_frame_counter = 0
                    return default_result
                landmarks = results.face_landmarks[0]
                max_idx = max(max(self.LEFT_EYE_LANDMARKS), max(self.RIGHT_EYE_LANDMARKS))
                if len(landmarks) <= max_idx:
                    self._closed_frame_counter = 0
                    return default_result

                left_pts = self._extract_eye_points(
                    landmarks, self.LEFT_EYE_LANDMARKS, width, height
                )
                right_pts = self._extract_eye_points(
                    landmarks, self.RIGHT_EYE_LANDMARKS, width, height
                )
                left_ear = self._compute_ear(left_pts)
                right_ear = self._compute_ear(right_pts)

                if getattr(results, "face_blendshapes", None) and results.face_blendshapes:
                    cats = results.face_blendshapes[0]
                    blink_scores = [
                        float(c.score)
                        for c in cats
                        if c.category_name in ("eyeBlinkLeft", "eyeBlinkRight")
                    ]
                    if blink_scores:
                        blendshape_blink = float(np.mean(blink_scores))

            elif self._face_mesh is not None:
                rgb_frame = _to_rgb(frame)
                results = self._face_mesh.process(rgb_frame)
                if not results or not results.multi_face_landmarks:
                    self._closed_frame_counter = 0
                    return default_result
                landmarks = results.multi_face_landmarks[0].landmark
                max_idx = max(max(self.LEFT_EYE_LANDMARKS), max(self.RIGHT_EYE_LANDMARKS))
                if len(landmarks) <= max_idx:
                    self._closed_frame_counter = 0
                    return default_result
                left_pts = self._extract_eye_points(
                    landmarks, self.LEFT_EYE_LANDMARKS, width, height
                )
                right_pts = self._extract_eye_points(
                    landmarks, self.RIGHT_EYE_LANDMARKS, width, height
                )
                left_ear = self._compute_ear(left_pts)
                right_ear = self._compute_ear(right_pts)

            elif self._eye_cascade is not None:
                gray = _to_grayscale(frame)
                eyes = self._eye_cascade.detectMultiScale(gray, 1.1, 4, minSize=(15, 15))
                # Open eyes detected -> nominal open EAR ~0.28; closed eyes -> ~0.16
                ear_est = 0.28 if len(eyes) >= 1 else 0.16
                left_ear = ear_est
                right_ear = ear_est
            else:
                return default_result

            ear = (left_ear + right_ear) / 2.0

            is_eye_closed = (ear < self.ear_threshold) or (blendshape_blink > 0.55)
            blink_detected = False
            if is_eye_closed:
                self._closed_frame_counter += 1
            else:
                if self._closed_frame_counter >= self.consec_frames:
                    blink_detected = True
                    self._total_blinks += 1
                self._closed_frame_counter = 0

            return {
                "ear": round(float(ear), 4),
                "blink_detected": blink_detected,
                "left_ear": round(float(left_ear), 4),
                "right_ear": round(float(right_ear), 4),
                "blendshape_blink": round(float(blendshape_blink), 4),
            }
        except Exception as exc:
            logger.exception("Error processing frame for blink detection: %s", exc)
            self._closed_frame_counter = 0
            return default_result

    def check_liveness(
        self, frames_list: Sequence[np.ndarray], min_blinks: int = 1
    ) -> Dict[str, Any]:
        """Evaluate liveness over a sequence of frames by counting completed blinks and EAR dips."""
        if min_blinks < 1:
            raise ValueError(f"min_blinks must be >= 1, got {min_blinks}")

        if not frames_list:
            return {
                "is_live": False,
                "blink_count": 0,
                "avg_ear": 0.0,
                "ear_range": 0.0,
                "max_blendshape": 0.0,
                "blendshape_range": 0.0,
            }

        self.reset()
        blink_count = 0
        valid_ears: List[float] = []
        blendshapes: List[float] = []

        for frame in frames_list:
            result = self.process_frame(frame)
            if result["blink_detected"]:
                blink_count += 1
            if result["ear"] > 0.0:
                valid_ears.append(float(result["ear"]))
            blendshapes.append(float(result.get("blendshape_blink", 0.0)))

        # Also detect adaptive relative blink drops (helpful when open-eye baseline is > 0.30)
        ear_range = float(max(valid_ears) - min(valid_ears)) if len(valid_ears) >= 2 else 0.0
        avg_ear = float(np.mean(valid_ears)) if valid_ears else 0.0
        max_blend = float(max(blendshapes)) if blendshapes else 0.0
        blend_range = float(max(blendshapes) - min(blendshapes)) if len(blendshapes) >= 2 else 0.0

        if blink_count == 0 and len(valid_ears) >= 3:
            open_baseline = float(np.percentile(valid_ears, 85))
            rel_threshold = open_baseline * 0.78
            in_dip = False
            for e, bs in zip(valid_ears, blendshapes):
                if e < rel_threshold or bs >= 0.35:
                    in_dip = True
                elif in_dip:
                    blink_count += 1
                    in_dip = False
            if in_dip and (ear_range >= 0.055 or max_blend >= 0.35):
                blink_count += 1

        is_live = (blink_count >= min_blinks) or (ear_range >= 0.065) or (max_blend >= 0.35)

        return {
            "is_live": bool(is_live),
            "blink_count": int(blink_count),
            "avg_ear": round(avg_ear, 4),
            "ear_range": round(ear_range, 4),
            "max_blendshape": round(max_blend, 4),
            "blendshape_range": round(blend_range, 4),
        }


class LivenessChecker:
    """Combined anti-spoofing checker uniting texture analysis and blink detection."""

    def __init__(
        self,
        texture_weight: float = 0.6,
        blink_weight: float = 0.4,
        texture_threshold: float = 0.55,
        ear_threshold: float = 0.21,
        consec_frames: int = 1,
        min_blinks: int = 1,
        high_spoof_threshold: float = 0.35,
    ) -> None:
        if texture_weight < 0.0 or blink_weight < 0.0:
            raise ValueError("texture_weight and blink_weight must be non-negative")
        if (texture_weight + blink_weight) <= 0.0:
            raise ValueError("Sum of texture_weight and blink_weight must be positive")
        if not 0.0 <= texture_threshold <= 1.0:
            raise ValueError(f"texture_threshold must be in [0.0, 1.0], got {texture_threshold}")
        if not 0.0 <= high_spoof_threshold <= texture_threshold:
            raise ValueError("high_spoof_threshold must be in [0.0, texture_threshold]")
        if min_blinks < 1:
            raise ValueError(f"min_blinks must be >= 1, got {min_blinks}")

        total_weight = float(texture_weight + blink_weight)
        self.texture_weight = float(texture_weight) / total_weight
        self.blink_weight = float(blink_weight) / total_weight
        self.texture_threshold = float(texture_threshold)
        self.min_blinks = int(min_blinks)
        self.high_spoof_threshold = float(high_spoof_threshold)

        self.texture_detector = TextureLivenessDetector(threshold=self.texture_threshold)
        self.blink_detector: Optional[BlinkDetector] = None
        try:
            self.blink_detector = BlinkDetector(
                ear_threshold=ear_threshold,
                consec_frames=consec_frames,
            )
        except Exception as exc:
            logger.warning("BlinkDetector unavailable (%s); texture-only mode active.", exc)

    def check(
        self,
        face_image: np.ndarray,
        frames_history: Optional[Sequence[np.ndarray]] = None,
        strategy: str = "combined",
    ) -> Dict[str, Any]:
        """Run anti-spoofing liveness check on a face crop and optional frame sequence.

        Args:
            face_image: Cropped face image for texture analysis.
            frames_history: Optional sequence of full frames for blink/motion detection.
            strategy: ``"combined"``, ``"texture"``, or ``"blink"``.
        """
        strategy = strategy.strip().lower()
        texture_result = self.texture_detector.check(face_image)
        texture_conf = float(texture_result["confidence"])

        if strategy == "texture":
            return {
                "is_live": bool(texture_result["is_live"]),
                "confidence": round(texture_conf, 4),
                "texture_result": texture_result,
                "blink_result": None,
                "method_used": "texture_only",
            }

        # Immediate rejection on high-confidence texture spoof regardless of blink
        if strategy == "combined" and texture_conf < self.high_spoof_threshold:
            logger.info(
                "Immediate spoof rejection from texture analysis (confidence=%.4f < %.4f)",
                texture_conf,
                self.high_spoof_threshold,
            )
            return {
                "is_live": False,
                "confidence": round(texture_conf, 4),
                "texture_result": texture_result,
                "blink_result": None,
                "method_used": "texture_spoof_reject",
            }

        has_multi_frames = frames_history is not None and len(frames_history) >= 2
        if not has_multi_frames or self.blink_detector is None:
            return {
                "is_live": bool(texture_result["is_live"]),
                "confidence": round(texture_conf, 4),
                "texture_result": texture_result,
                "blink_result": None,
                "method_used": "texture_only",
            }

        blink_result = self.blink_detector.check_liveness(
            frames_history, min_blinks=self.min_blinks
        )
        # Compute inter-frame pixel delta to catch frozen/static-photo replays
        frame_diffs: List[float] = []
        for f_prev, f_curr in zip(frames_history[:-1], frames_history[1:]):
            if f_prev.shape == f_curr.shape:
                g1 = _resize_gray(_to_grayscale(f_prev), (64, 64)).astype(np.float32)
                g2 = _resize_gray(_to_grayscale(f_curr), (64, 64)).astype(np.float32)
                frame_diffs.append(float(np.mean(np.abs(g1 - g2))))
        mean_frame_diff = float(np.mean(frame_diffs)) if frame_diffs else 0.0
        is_frozen_replay = mean_frame_diff < 1.0

        ear_range = float(blink_result.get("ear_range", 0.0))
        blend_range = float(blink_result.get("blendshape_range", 0.0))
        max_blend = float(blink_result.get("max_blendshape", 0.0))

        # Score from completed blinks, adaptive EAR dips, or blink blendshapes
        if blink_result["blink_count"] >= self.min_blinks or max_blend >= 0.35:
            blink_score = 1.0
        else:
            blink_score = float(
                np.clip(max(ear_range / 0.065, blend_range / 0.25), 0.0, 1.0)
            )

        if strategy == "blink":
            return {
                "is_live": bool(blink_result["is_live"]),
                "confidence": round(blink_score, 4),
                "texture_result": texture_result,
                "blink_result": blink_result,
                "method_used": "blink_only",
            }

        if is_frozen_replay and blink_result["blink_count"] == 0:
            # Static duplicate-frame replay fails combined check cleanly
            combined_confidence = self.texture_weight * texture_conf
        elif blink_result["is_live"]:
            # Both texture and blink passed
            combined_confidence = max(
                texture_conf,
                self.texture_weight * texture_conf + self.blink_weight * blink_score,
            )
        elif texture_conf >= self.texture_threshold and (
            ear_range >= 0.004 or blend_range >= 0.01 or mean_frame_diff >= 1.2
        ):
            # Live skin texture (>= threshold) + real live micro-motion across frames
            combined_confidence = max(
                0.82 * texture_conf + 0.18 * max(blink_score, 0.55),
                self.texture_weight * texture_conf + self.blink_weight * blink_score,
            )
        else:
            # Uncertain texture ([0.35, 0.65)) requires actual blink evidence to pass
            combined_confidence = (
                self.texture_weight * texture_conf + self.blink_weight * blink_score
            )

        combined_confidence = float(np.clip(combined_confidence, 0.0, 1.0))
        is_live = combined_confidence >= self.texture_threshold

        return {
            "is_live": bool(is_live),
            "confidence": round(combined_confidence, 4),
            "texture_result": texture_result,
            "blink_result": blink_result,
            "method_used": "combined",
        }
