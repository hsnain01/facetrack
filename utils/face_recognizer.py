"""Face recognition embedding extraction, matching, and database persistence.

Provides :class:`FaceRecognizer` supporting:
- Deep face embeddings via InsightFace ArcFace (``buffalo_sc`` MobileFaceNet default
  or ``buffalo_l`` ResNet-50, 512-dim L2-normalized vectors).
- Classical baseline features via OpenCV LBPH
  (``cv2.face.LBPHFaceRecognizer_create()``).
- Open-set identification with configurable cosine or Euclidean similarity
  thresholds and three-zone policy (Accept / Flag / Reject Unknown).
"""

from __future__ import annotations

import logging
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

EmbeddingDatabase = Dict[Any, Any]
IdentificationResult = Tuple[str, Optional[Any], float]


class FaceRecognizer:
    """Extract face embeddings and perform open-set identity matching.

    Attributes:
        model_type: Active recognition backend (``"arcface"`` or ``"lbph"``).
        arcface_model: InsightFace model pack name (``"buffalo_sc"`` or ``"buffalo_l"``).
    """

    _SUPPORTED_MODELS = ("arcface", "lbph")
    _SUPPORTED_METRICS = ("cosine", "euclidean")
    _ARCFACE_INPUT_SIZE = (112, 112)
    _LBPH_INPUT_SIZE = (112, 112)

    def __init__(
        self,
        model_type: str = "arcface",
        arcface_model: str = "buffalo_sc",
        providers: Optional[List[str]] = None,
    ) -> None:
        """Initialize the face recognizer with the chosen model backend.

        Args:
            model_type: ``"arcface"`` or ``"lbph"``.
            arcface_model: InsightFace pack name (default ``"buffalo_sc"`` for fast
                laptop CPU inference; also supports ``"buffalo_l"``).
            providers: Optional ONNX Runtime execution providers list.
        """
        normalized_type = model_type.strip().lower()
        if normalized_type not in self._SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model_type {model_type!r}. "
                f"Choose from {self._SUPPORTED_MODELS}."
            )

        self.model_type: str = normalized_type
        self.arcface_model: str = arcface_model.strip()
        self._providers: List[str] = providers or ["CPUExecutionProvider"]
        self._face_app: Any = None
        self._arcface_rec_model: Any = None
        self._lbph_params: Dict[str, int] = {
            "radius": 1,
            "neighbors": 8,
            "grid_x": 8,
            "grid_y": 8,
        }
        self._lbph_recognizer: Any = None

        if self.model_type == "arcface":
            self._init_arcface()
        else:
            self._init_lbph()

    @property
    def face_app(self) -> Any:
        """Expose underlying InsightFace FaceAnalysis instance for detector sharing."""
        return self._face_app

    def _init_arcface(self) -> None:
        """Initialize InsightFace FaceAnalysis with the selected ArcFace model pack."""
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise ImportError(
                "insightface is required for model_type='arcface'. "
                "Install it with: pip install insightface onnxruntime"
            ) from exc

        try:
            app = FaceAnalysis(name=self.arcface_model, providers=self._providers)
            ctx_id = 0 if "CUDAExecutionProvider" in self._providers else -1
            app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize InsightFace {self.arcface_model} model: {exc}"
            ) from exc

        self._face_app = app
        self._arcface_rec_model = app.models.get("recognition")
        if self._arcface_rec_model is None:
            raise RuntimeError(
                f"InsightFace '{self.arcface_model}' loaded without a 'recognition' model."
            )

        logger.info(
            "FaceRecognizer initialized with ArcFace (%s, providers=%s)",
            self.arcface_model,
            self._providers,
        )

    def _init_lbph(self) -> None:
        """Validate and initialize OpenCV LBPH recognizer."""
        face_module = getattr(cv2, "face", None)
        if face_module is None or not hasattr(face_module, "LBPHFaceRecognizer_create"):
            raise ImportError(
                "cv2.face.LBPHFaceRecognizer_create is unavailable. "
                "Install opencv-contrib-python for model_type='lbph'."
            )

        self._lbph_recognizer = cv2.face.LBPHFaceRecognizer_create(**self._lbph_params)
        logger.info(
            "FaceRecognizer initialized with OpenCV LBPH (%s)", self._lbph_params
        )

    @staticmethod
    def _validate_image(face_image: np.ndarray) -> np.ndarray:
        """Validate and convert input face image to contiguous uint8 BGR."""
        if (
            face_image is None
            or not isinstance(face_image, np.ndarray)
            or face_image.size == 0
        ):
            raise ValueError("face_image must be a non-empty NumPy array.")

        if face_image.ndim == 2:
            bgr = cv2.cvtColor(face_image, cv2.COLOR_GRAY2BGR)
        elif face_image.ndim == 3 and face_image.shape[2] == 4:
            bgr = cv2.cvtColor(face_image, cv2.COLOR_BGRA2BGR)
        elif face_image.ndim == 3 and face_image.shape[2] == 3:
            bgr = face_image
        else:
            raise ValueError(
                f"Unsupported face_image shape {face_image.shape}; "
                "expected (H, W) or (H, W, 3/4)."
            )

        if bgr.dtype != np.uint8:
            bgr = np.clip(bgr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(bgr)

    @staticmethod
    def _l2_normalize(vector: np.ndarray) -> np.ndarray:
        """Return L2-normalized float32 1D vector."""
        vec = np.asarray(vector, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            return vec / norm
        return vec

    @staticmethod
    def average_embeddings(embeddings: Sequence[np.ndarray]) -> np.ndarray:
        """Compute L2-normalized mean embedding across multiple samples."""
        if not embeddings:
            raise ValueError("Cannot average an empty sequence of embeddings.")
        stacked = np.stack(
            [np.asarray(e, dtype=np.float32).ravel() for e in embeddings], axis=0
        )
        mean_vec = np.mean(stacked, axis=0)
        return FaceRecognizer._l2_normalize(mean_vec)

    def get_embedding(self, face_image: np.ndarray) -> np.ndarray:
        """Extract a normalized feature embedding from a face image.

        Accepts either a 112x112 aligned crop (fast direct path) or a larger
        face crop / full frame (runs 5-point detection + norm_crop if available).
        """
        bgr = self._validate_image(face_image)

        if self.model_type == "arcface":
            return self._get_arcface_embedding(bgr)
        return self._get_lbph_embedding(bgr)

    def _get_arcface_embedding(self, bgr: np.ndarray) -> np.ndarray:
        """Extract a 512-dim L2-normalized ArcFace embedding."""
        h, w = bgr.shape[:2]

        # If not already an aligned 112x112 crop, try full InsightFace pipeline
        # so SCRFD 5-point landmarks can normalize pose before embedding.
        if (w, h) != self._ARCFACE_INPUT_SIZE and self._face_app is not None:
            try:
                faces = self._face_app.get(bgr)
                if faces:
                    best_face = max(
                        faces,
                        key=lambda f: float(getattr(f, "det_score", 0.0)),
                    )
                    emb = getattr(best_face, "normed_embedding", None)
                    if emb is None:
                        emb = getattr(best_face, "embedding", None)
                    if emb is not None:
                        return self._l2_normalize(emb)
            except Exception as exc:
                logger.debug(
                    "InsightFace full-frame detection failed (%s); "
                    "falling back to direct recognition crop.",
                    exc,
                )

        if (w, h) != self._ARCFACE_INPUT_SIZE:
            interp = (
                cv2.INTER_AREA
                if (w > self._ARCFACE_INPUT_SIZE[0] or h > self._ARCFACE_INPUT_SIZE[1])
                else cv2.INTER_LINEAR
            )
            crop = cv2.resize(bgr, self._ARCFACE_INPUT_SIZE, interpolation=interp)
        else:
            crop = bgr

        try:
            feat = self._arcface_rec_model.get_feat(crop)
        except Exception as exc:
            raise RuntimeError(f"ArcFace embedding extraction failed: {exc}") from exc

        embedding = self._l2_normalize(feat)
        if embedding.shape[0] != 512:
            raise RuntimeError(
                f"Expected 512-dim ArcFace embedding, got shape {embedding.shape}."
            )
        return embedding

    def _get_lbph_embedding(self, bgr: np.ndarray) -> np.ndarray:
        """Extract an L2-normalized LBPH spatial histogram descriptor."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        if (w, h) != self._LBPH_INPUT_SIZE:
            interp = (
                cv2.INTER_AREA
                if (w > self._LBPH_INPUT_SIZE[0] or h > self._LBPH_INPUT_SIZE[1])
                else cv2.INTER_LINEAR
            )
            gray = cv2.resize(gray, self._LBPH_INPUT_SIZE, interpolation=interp)
        gray = cv2.equalizeHist(gray)

        try:
            recognizer = cv2.face.LBPHFaceRecognizer_create(**self._lbph_params)
            recognizer.train([gray], np.array([0], dtype=np.int32))
            histograms = recognizer.getHistograms()
            if not histograms:
                raise RuntimeError("LBPH getHistograms() returned empty result.")
            return self._l2_normalize(histograms[0])
        except Exception as exc:
            raise RuntimeError(f"LBPH feature extraction failed: {exc}") from exc

    def compare_embeddings(
        self,
        emb1: np.ndarray,
        emb2: np.ndarray,
        metric: str = "cosine",
    ) -> float:
        """Compute similarity between two embedding vectors."""
        norm_metric = metric.strip().lower()
        if norm_metric not in self._SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported metric {metric!r}. Choose from {self._SUPPORTED_METRICS}."
            )

        v1 = np.asarray(emb1, dtype=np.float64).ravel()
        v2 = np.asarray(emb2, dtype=np.float64).ravel()

        if v1.size == 0 or v2.size == 0:
            raise ValueError("Embeddings must be non-empty.")
        if v1.shape != v2.shape:
            raise ValueError(
                f"Embedding dimension mismatch: {v1.shape} vs {v2.shape}."
            )

        if norm_metric == "cosine":
            norm1 = float(np.linalg.norm(v1))
            norm2 = float(np.linalg.norm(v2))
            if norm1 <= 1e-12 or norm2 <= 1e-12:
                return 0.0
            similarity = float(np.dot(v1, v2) / (norm1 * norm2))
            return float(np.clip(similarity, -1.0, 1.0))

        distance = float(np.linalg.norm(v1 - v2))
        return float(1.0 / (1.0 + distance))

    @staticmethod
    def _unpack_database_entry(
        student_id: Any, entry: Any
    ) -> Tuple[str, str, List[np.ndarray]]:
        """Normalize database records into (name, roll_no, embeddings)."""
        if isinstance(entry, dict):
            name = str(entry.get("name", student_id))
            roll_no = str(entry.get("roll_no", "N/A"))
            if "embeddings" in entry and entry["embeddings"] is not None:
                raw_embs = entry["embeddings"]
                embs = [np.asarray(e, dtype=np.float32).ravel() for e in raw_embs]
            elif "embedding" in entry and entry["embedding"] is not None:
                embs = [np.asarray(entry["embedding"], dtype=np.float32).ravel()]
            else:
                embs = []
            return name, roll_no, embs

        if isinstance(entry, (list, tuple)) and len(entry) == 2 and isinstance(entry[0], str):
            return entry[0], "N/A", [np.asarray(entry[1], dtype=np.float32).ravel()]

        if isinstance(entry, (list, tuple)) and entry and isinstance(entry[0], np.ndarray):
            return str(student_id), "N/A", [
                np.asarray(e, dtype=np.float32).ravel() for e in entry
            ]

        if isinstance(entry, np.ndarray):
            return str(student_id), "N/A", [np.asarray(entry, dtype=np.float32).ravel()]

        try:
            arr = np.asarray(entry, dtype=np.float32).ravel()
            if arr.size > 0:
                return str(student_id), "N/A", [arr]
        except (TypeError, ValueError):
            pass

        return str(student_id), "N/A", []

    def identify(
        self,
        embedding: np.ndarray,
        database: EmbeddingDatabase,
        threshold: float = 0.45,
        metric: str = "cosine",
    ) -> IdentificationResult:
        """Identify a face embedding against an enrolled database (open-set)."""
        res = self.identify_with_policy(
            embedding=embedding,
            database=database,
            accept_threshold=threshold,
            flag_threshold=threshold,
            metric=metric,
        )
        if not res["matched"]:
            return ("Unknown", None, 0.0)
        return (res["name"], res["student_id"], res["confidence"])

    def identify_with_policy(
        self,
        embedding: np.ndarray,
        database: EmbeddingDatabase,
        accept_threshold: float = 0.45,
        flag_threshold: float = 0.35,
        metric: str = "cosine",
        min_margin: float = 0.0,
    ) -> Dict[str, Any]:
        """Three-zone open-set recognition: Accept / Flag / Reject Unknown.

        - ``score >= accept_threshold`` -> ``decision="accept"``, ``matched=True``
          (downgraded to ``"flag"`` if ``min_margin > 0`` and runner-up is closer than ``min_margin``)
        - ``flag_threshold <= score < accept_threshold`` -> ``decision="flag"``, ``flagged=True``
        - ``score < flag_threshold`` -> ``decision="reject"``, ``name="Unknown"``, ``student_id=None``
          (strictly refuses to guess an identity for unknown persons).
        """
        empty_res = {
            "matched": False,
            "flagged": False,
            "ambiguous": False,
            "decision": "reject",
            "student_id": None,
            "name": "Unknown",
            "roll_no": "N/A",
            "confidence": 0.0,
            "raw_score": 0.0,
            "second_best_name": "",
            "second_best_score": 0.0,
            "margin": 1.0,
        }
        if embedding is None or not database:
            return empty_res

        query = np.asarray(embedding, dtype=np.float32).ravel()
        if query.size == 0:
            return empty_res

        best_name = "Unknown"
        best_roll = "N/A"
        best_id: Optional[Any] = None
        best_score = float("-inf")
        second_name = ""
        second_score = float("-inf")
        candidates_compared = 0

        for student_id, entry in database.items():
            name, roll_no, ref_embeddings = self._unpack_database_entry(student_id, entry)
            student_best = float("-inf")
            for ref_emb in ref_embeddings:
                try:
                    score = self.compare_embeddings(query, ref_emb, metric=metric)
                except ValueError as exc:
                    logger.warning(
                        "Skipping invalid embedding for student_id=%r: %s",
                        student_id,
                        exc,
                    )
                    continue
                if score > student_best:
                    student_best = score

            if student_best == float("-inf"):
                continue

            candidates_compared += 1
            if student_best > best_score:
                second_score = best_score
                second_name = best_name
                best_score = student_best
                best_id = student_id
                best_name = name
                best_roll = roll_no
            elif student_best > second_score:
                second_score = student_best
                second_name = name

        if best_id is None or best_score == float("-inf"):
            return empty_res

        clamped_conf = float(np.clip(best_score, 0.0, 1.0))
        clamped_second = float(np.clip(second_score, 0.0, 1.0)) if second_score != float("-inf") else 0.0
        margin = float(best_score - second_score) if candidates_compared >= 2 and second_score != float("-inf") else 1.0

        if best_score >= accept_threshold:
            if min_margin > 0.0 and candidates_compared >= 2 and margin < min_margin:
                return {
                    "matched": False,
                    "flagged": True,
                    "ambiguous": True,
                    "decision": "flag",
                    "student_id": best_id,
                    "name": best_name,
                    "roll_no": best_roll,
                    "confidence": round(clamped_conf, 4),
                    "raw_score": round(float(best_score), 4),
                    "second_best_name": second_name,
                    "second_best_score": round(clamped_second, 4),
                    "margin": round(margin, 4),
                }
            return {
                "matched": True,
                "flagged": False,
                "ambiguous": False,
                "decision": "accept",
                "student_id": best_id,
                "name": best_name,
                "roll_no": best_roll,
                "confidence": round(clamped_conf, 4),
                "raw_score": round(float(best_score), 4),
                "second_best_name": second_name,
                "second_best_score": round(clamped_second, 4),
                "margin": round(margin, 4),
            }

        if best_score >= flag_threshold:
            return {
                "matched": False,
                "flagged": True,
                "ambiguous": False,
                "decision": "flag",
                "student_id": best_id,
                "name": best_name,
                "roll_no": best_roll,
                "confidence": round(clamped_conf, 4),
                "raw_score": round(float(best_score), 4),
                "second_best_name": second_name,
                "second_best_score": round(clamped_second, 4),
                "margin": round(margin, 4),
            }

        return {
            "matched": False,
            "flagged": False,
            "ambiguous": False,
            "decision": "reject",
            "student_id": None,
            "name": "Unknown",
            "roll_no": "N/A",
            "confidence": round(clamped_conf, 4),
            "raw_score": round(float(best_score), 4),
            "second_best_name": second_name,
            "second_best_score": round(clamped_second, 4),
            "margin": round(margin, 4),
        }

    def load_database(self, db_path: Union[str, os.PathLike[str]]) -> EmbeddingDatabase:
        """Load an enrolled face embedding database from a pickle file."""
        path = Path(db_path)
        if not path.exists():
            logger.warning("Embedding database not found at %s; returning empty dict.", path)
            return {}

        try:
            with path.open("rb") as fh:
                data = pickle.load(fh)
        except Exception as exc:
            raise RuntimeError(f"Failed to load database from {path}: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"Expected dictionary in embedding database {path}, got {type(data).__name__}."
            )

        logger.info("Loaded %d entries from embedding database %s", len(data), path)
        return data

    def save_database(
        self,
        database: EmbeddingDatabase,
        db_path: Union[str, os.PathLike[str]],
    ) -> None:
        """Persist an embedding database to disk as a pickle file atomically."""
        if not isinstance(database, dict):
            raise TypeError(
                f"database must be a dict, got {type(database).__name__}."
            )

        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        tmp_path: Optional[Path] = None
        try:
            fd, raw_tmp = tempfile.mkstemp(
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=str(path.parent),
            )
            tmp_path = Path(raw_tmp)
            with os.fdopen(fd, "wb") as fh:
                pickle.dump(database, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, path)
            logger.info("Saved %d entries to embedding database %s", len(database), path)
        except Exception as exc:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise RuntimeError(f"Failed to save database to {path}: {exc}") from exc
