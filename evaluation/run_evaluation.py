"""End-to-end evaluation runner for the face recognition attendance system.

Supports:
- Real classroom/custom test datasets (`--test-dir data/test`)
- Real public Olivetti Faces benchmark (`--benchmark-olivetti`)
- Synthetic score verification (`--synthetic`)
- Side-by-side ArcFace vs. LBPH comparison (`--compare-models`)
- Latency, hardware footprint, ablation, and error-analysis reporting
"""

import argparse
import csv
import itertools
import json
import os
import platform
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "data" / ".mplcache"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    compute_apcer_bpcer,
    compute_classification_metrics,
    compute_eer,
    compute_far_frr,
    fairness_report,
    generate_full_report,
    robustness_report,
)
from utils.face_detector import FaceDetector  # noqa: E402
from utils.face_recognizer import FaceRecognizer  # noqa: E402
from utils.liveness_detector import LivenessChecker, TextureLivenessDetector  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
PAIR_SUFFIX_RE = re.compile(r"(?:[_-](?:1|2|a|b|left|right|probe|gallery))$", re.IGNORECASE)

RecognizerFn = Callable[[Path, Path], float]
LivenessFn = Callable[[Path], float]


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _load_pairs_from_dir(pair_dir: Path) -> List[Tuple[Path, Path]]:
    """Load image pairs from subdirectories, manifest files, or paired filenames."""
    if not pair_dir.exists():
        return []

    pairs: List[Tuple[Path, Path]] = []

    json_manifest = pair_dir / "pairs.json"
    if json_manifest.is_file():
        with open(json_manifest, "r", encoding="utf-8") as f:
            raw_pairs = json.load(f)
        for item in raw_pairs:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                p1, p2 = Path(item[0]), Path(item[1])
                if not p1.is_absolute():
                    p1 = pair_dir / p1
                if not p2.is_absolute():
                    p2 = pair_dir / p2
                if p1.is_file() and p2.is_file():
                    pairs.append((p1, p2))
        if pairs:
            return pairs

    csv_manifest = pair_dir / "pairs.csv"
    if csv_manifest.is_file():
        with open(csv_manifest, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2 and not row[0].strip().lower().startswith("img"):
                    p1, p2 = Path(row[0].strip()), Path(row[1].strip())
                    if not p1.is_absolute():
                        p1 = pair_dir / p1
                    if not p2.is_absolute():
                        p2 = pair_dir / p2
                    if p1.is_file() and p2.is_file():
                        pairs.append((p1, p2))
        if pairs:
            return pairs

    subdirs = sorted(p for p in pair_dir.iterdir() if p.is_dir())
    for sub in subdirs:
        imgs = sorted(p for p in sub.iterdir() if _is_image_file(p))
        if len(imgs) >= 2:
            for img_a, img_b in itertools.combinations(imgs, 2):
                pairs.append((img_a, img_b))

    flat_imgs = sorted(p for p in pair_dir.iterdir() if _is_image_file(p))
    if flat_imgs:
        grouped: Dict[str, List[Path]] = {}
        for img_path in flat_imgs:
            key = PAIR_SUFFIX_RE.sub("", img_path.stem)
            grouped.setdefault(key, []).append(img_path)

        if any(len(group) >= 2 for group in grouped.values()):
            for key in sorted(grouped):
                group = grouped[key]
                if len(group) >= 2:
                    for img_a, img_b in itertools.combinations(group, 2):
                        pairs.append((img_a, img_b))
        elif len(flat_imgs) >= 2:
            for i in range(0, len(flat_imgs) - 1, 2):
                pairs.append((flat_imgs[i], flat_imgs[i + 1]))

    return pairs


def _load_images_from_dir(img_dir: Path) -> List[Path]:
    if not img_dir.exists():
        return []
    return sorted(p for p in img_dir.rglob("*") if _is_image_file(p))


def load_test_data(test_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load test pairs and liveness samples from ``data/test/``."""
    base = Path(test_dir)
    return {
        "genuine_pairs": _load_pairs_from_dir(base / "genuine"),
        "impostor_pairs": _load_pairs_from_dir(base / "impostor"),
        "spoof_images": _load_images_from_dir(base / "spoof"),
        "live_images": _load_images_from_dir(base / "live"),
    }


def _read_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is not None:
        return img
    with Image.open(path) as pil_img:
        return cv2.cvtColor(np.asarray(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def build_project_recognizer(
    model_type: str = "arcface",
    arcface_model: str = Config.ARCFACE_MODEL_NAME,
    metric: str = "cosine",
) -> Tuple[RecognizerFn, str, List[float]]:
    """Build a cached project recognizer scorer + latency tracker using utils/."""
    rec = FaceRecognizer(model_type=model_type, arcface_model=arcface_model)
    det = FaceDetector(
        min_confidence=0.5,
        backend="auto",
        insightface_app=rec.face_app,
    )
    emb_cache: Dict[str, np.ndarray] = {}
    latencies_ms: List[float] = []

    def _embed_path(path: Path) -> np.ndarray:
        key = str(path)
        if key in emb_cache:
            return emb_cache[key]
        t0 = time.perf_counter()
        bgr = _read_bgr(path)
        faces = det.detect_faces(bgr)
        if faces:
            crop = det.align_face(
                bgr,
                faces[0]["bbox"],
                target_size=(112, 112),
                landmarks=faces[0].get("landmarks"),
                kps=faces[0].get("kps"),
            )
        else:
            crop = bgr
        emb = rec.get_embedding(crop)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        emb_cache[key] = emb
        return emb

    def _score_pair(p1: Path, p2: Path) -> float:
        e1 = _embed_path(p1)
        e2 = _embed_path(p2)
        return float(rec.compare_embeddings(e1, e2, metric=metric))

    label = f"utils.FaceRecognizer({model_type}" + (f":{arcface_model})" if model_type == "arcface" else ")")
    return _score_pair, label, latencies_ms


def build_project_liveness_detector(
    texture_threshold: float = Config.TEXTURE_THRESHOLD,
) -> Tuple[LivenessFn, str, List[float]]:
    """Build project liveness scorer + latency tracker using utils.liveness_detector."""
    tex = TextureLivenessDetector(threshold=texture_threshold)
    det = FaceDetector(min_confidence=0.4, backend="haar")
    latencies_ms: List[float] = []

    def _score_image(path: Path) -> float:
        t0 = time.perf_counter()
        bgr = _read_bgr(path)
        faces = det.detect_faces(bgr)
        if faces:
            x, y, w, h = faces[0]["bbox"]
            crop = bgr[y : y + h, x : x + w]
        else:
            crop = bgr
        res = tex.check(crop)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return float(res["confidence"])

    return _score_image, "utils.TextureLivenessDetector(LBP+FFT)", latencies_ms


def _run_liveness_ablation(
    genuine_scores: Sequence[float],
    impostor_scores: Sequence[float],
    genuine_liveness: Sequence[float],
    impostor_liveness: Sequence[float],
    spoof_preds: Sequence[float],
    live_preds: Sequence[float],
    rec_threshold: float,
    liveness_threshold: float,
) -> Dict[str, Any]:
    """Compare system performance without liveness gating vs. with liveness gating."""
    gen_arr = np.asarray(genuine_scores, dtype=np.float64)
    imp_arr = np.asarray(impostor_scores, dtype=np.float64)
    gen_live = np.asarray(genuine_liveness, dtype=np.float64)
    imp_live = np.asarray(impostor_liveness, dtype=np.float64)
    spoof_arr = np.asarray(spoof_preds, dtype=np.float64)
    live_arr = np.asarray(live_preds, dtype=np.float64)

    y_true = np.concatenate(
        [np.ones(gen_arr.size, dtype=np.int32), np.zeros(imp_arr.size, dtype=np.int32)]
    )

    y_pred_no_live = np.concatenate(
        [
            (gen_arr >= rec_threshold).astype(np.int32),
            (imp_arr >= rec_threshold).astype(np.int32),
        ]
    )
    cls_no_live = compute_classification_metrics(y_true, y_pred_no_live)
    far_no_live = float(np.mean(imp_arr >= rec_threshold))
    frr_no_live = float(np.mean(gen_arr < rec_threshold))

    without_liveness = {
        **cls_no_live,
        "far": far_no_live,
        "frr": frr_no_live,
        "tar": float(1.0 - frr_no_live),
        "apcer": 1.0,
        "bpcer": 0.0,
        "spoof_rejection_rate": 0.0,
    }

    y_pred_with_live = np.concatenate(
        [
            ((gen_arr >= rec_threshold) & (gen_live >= liveness_threshold)).astype(np.int32),
            ((imp_arr >= rec_threshold) & (imp_live >= liveness_threshold)).astype(np.int32),
        ]
    )
    cls_with_live = compute_classification_metrics(y_true, y_pred_with_live)
    far_with_live = float(
        np.mean((imp_arr >= rec_threshold) & (imp_live >= liveness_threshold))
    )
    frr_with_live = float(
        np.mean((gen_arr < rec_threshold) | (gen_live < liveness_threshold))
    )
    apcer, bpcer = compute_apcer_bpcer(
        spoof_arr, live_arr, threshold=liveness_threshold
    )

    with_liveness = {
        **cls_with_live,
        "far": far_with_live,
        "frr": frr_with_live,
        "tar": float(1.0 - frr_with_live),
        "apcer": float(apcer),
        "bpcer": float(bpcer),
        "spoof_rejection_rate": float(1.0 - apcer),
    }

    return {
        "recognition_threshold": float(rec_threshold),
        "liveness_threshold": float(liveness_threshold),
        "without_liveness": without_liveness,
        "with_liveness": with_liveness,
        "deltas": {
            "accuracy_delta": float(with_liveness["accuracy"] - without_liveness["accuracy"]),
            "far_delta": float(with_liveness["far"] - without_liveness["far"]),
            "frr_delta": float(with_liveness["frr"] - without_liveness["frr"]),
            "spoof_rejection_gain": float(
                with_liveness["spoof_rejection_rate"]
                - without_liveness["spoof_rejection_rate"]
            ),
        },
    }


def _collect_hardware_stats(
    rec_latencies_ms: Sequence[float],
    live_latencies_ms: Sequence[float],
) -> Dict[str, Any]:
    """Record hardware info, per-face latency, memory RSS, and model footprint."""
    insightface_dir = Path.home() / ".insightface" / "models" / Config.ARCFACE_MODEL_NAME
    mp_dir = Path(Config.MEDIAPIPE_MODEL_DIR)
    model_bytes = 0
    for d in (insightface_dir, mp_dir):
        if d.exists():
            model_bytes += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())

    max_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports in KiB
    rss_mb = max_rss_kb / (1024 * 1024) if sys.platform == "darwin" else max_rss_kb / 1024

    rec_arr = np.asarray(rec_latencies_ms, dtype=np.float64) if rec_latencies_ms else np.array([0.0])
    live_arr = np.asarray(live_latencies_ms, dtype=np.float64) if live_latencies_ms else np.array([0.0])

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "model_footprint_mb": round(model_bytes / (1024 * 1024), 2),
        "peak_rss_mb": round(float(rss_mb), 2),
        "recognition_mean_ms": round(float(np.mean(rec_arr)), 2),
        "recognition_p95_ms": round(float(np.percentile(rec_arr, 95)), 2),
        "liveness_mean_ms": round(float(np.mean(live_arr)), 2),
        "end_to_end_mean_ms": round(float(np.mean(rec_arr) + np.mean(live_arr)), 2),
    }


def _build_error_analysis(
    genuine_scores: Sequence[float],
    impostor_scores: Sequence[float],
    spoof_preds: Sequence[float],
    live_preds: Sequence[float],
    rec_threshold: float,
    live_threshold: float,
    genuine_labels: Optional[Sequence[str]] = None,
    impostor_labels: Optional[Sequence[str]] = None,
    spoof_labels: Optional[Sequence[str]] = None,
    live_labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Identify specific worst-case false accepts, false rejects, and spoof passes."""
    fa = []
    for idx, s in enumerate(impostor_scores):
        if s >= rec_threshold:
            fa.append({"sample": impostor_labels[idx] if impostor_labels else f"impostor_{idx}", "score": round(float(s), 4)})
    fa.sort(key=lambda x: x["score"], reverse=True)

    fr = []
    for idx, s in enumerate(genuine_scores):
        if s < rec_threshold:
            fr.append({"sample": genuine_labels[idx] if genuine_labels else f"genuine_{idx}", "score": round(float(s), 4)})
    fr.sort(key=lambda x: x["score"])

    spoof_pass = []
    for idx, s in enumerate(spoof_preds):
        if s >= live_threshold:
            spoof_pass.append({"sample": spoof_labels[idx] if spoof_labels else f"spoof_{idx}", "liveness_score": round(float(s), 4)})
    spoof_pass.sort(key=lambda x: x["liveness_score"], reverse=True)

    live_reject = []
    for idx, s in enumerate(live_preds):
        if s < live_threshold:
            live_reject.append({"sample": live_labels[idx] if live_labels else f"live_{idx}", "liveness_score": round(float(s), 4)})
    live_reject.sort(key=lambda x: x["liveness_score"])

    return {
        "false_accept_count": len(fa),
        "false_reject_count": len(fr),
        "spoof_pass_count": len(spoof_pass),
        "live_reject_count": len(live_reject),
        "top_false_accepts": fa[:5],
        "top_false_rejects": fr[:5],
        "top_spoof_passes": spoof_pass[:5],
        "top_live_rejects": live_reject[:5],
    }


def _generate_synthetic_scores(seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {
        "genuine_scores": np.clip(rng.normal(0.78, 0.10, size=120), 0.0, 1.0).tolist(),
        "impostor_scores": np.clip(rng.normal(0.24, 0.12, size=120), 0.0, 1.0).tolist(),
        "spoof_preds": np.clip(rng.normal(0.28, 0.12, size=100), 0.0, 1.0).tolist(),
        "live_preds": np.clip(rng.normal(0.79, 0.09, size=100), 0.0, 1.0).tolist(),
        "genuine_liveness": np.clip(rng.normal(0.81, 0.08, size=120), 0.0, 1.0).tolist(),
        "impostor_liveness": np.clip(rng.normal(0.79, 0.09, size=120), 0.0, 1.0).tolist(),
    }


def _run_olivetti_benchmark(
    model_type: str = "arcface",
    liveness_threshold: float = Config.TEXTURE_THRESHOLD,
    num_thresholds: int = 100,
    results_dir: Path = PROJECT_ROOT / "evaluation" / "results",
) -> Dict[str, Any]:
    """Run real evaluation on the public AT&T Olivetti Faces benchmark (40 people x 10 poses)."""
    from sklearn.datasets import fetch_olivetti_faces

    data = fetch_olivetti_faces(data_home=str(PROJECT_ROOT / "data" / "olivetti_cache"))
    images = (data.images * 255.0).astype(np.uint8)
    targets = data.target

    # Build genuine & impostor face crops (upscaled cleanly to 160x160 BGR for fair detector/recognizer input)
    rng = np.random.default_rng(42)
    rec = FaceRecognizer(model_type=model_type, arcface_model=Config.ARCFACE_MODEL_NAME)
    tex = TextureLivenessDetector(threshold=liveness_threshold)

    rec_latencies: List[float] = []
    live_latencies: List[float] = []
    embeddings: List[np.ndarray] = []
    img_live_scores: List[float] = []

    for img in images:
        bgr = cv2.cvtColor(cv2.resize(img, (160, 160), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        t0 = time.perf_counter()
        emb = rec.get_embedding(bgr)
        rec_latencies.append((time.perf_counter() - t0) * 1000.0)
        embeddings.append(emb)

        t1 = time.perf_counter()
        img_live_scores.append(float(tex.check(bgr)["confidence"]))
        live_latencies.append((time.perf_counter() - t1) * 1000.0)

    # Hold out last 8 identities (80 images) as unknown/impostors for open-set evaluation
    enrolled_mask = targets < 32
    unknown_mask = targets >= 32

    genuine_scores: List[float] = []
    impostor_scores: List[float] = []
    genuine_labels: List[str] = []
    impostor_labels: List[str] = []
    gen_live: List[float] = []
    imp_live: List[float] = []

    # Sample genuine pairs within enrolled subjects
    for person_id in range(32):
        idxs = np.where(targets == person_id)[0]
        for a, b in itertools.combinations(idxs[:6], 2):
            genuine_scores.append(float(rec.compare_embeddings(embeddings[a], embeddings[b])))
            genuine_labels.append(f"olivetti_person_{person_id}_idx{a}_vs_{b}")
            gen_live.append(img_live_scores[b])

    # Sample impostor pairs across different people + unknown subjects
    enrolled_idxs = np.where(enrolled_mask)[0]
    unknown_idxs = np.where(unknown_mask)[0]
    for _ in range(len(genuine_scores)):
        a = int(rng.choice(enrolled_idxs))
        b = int(rng.choice(unknown_idxs))
        impostor_scores.append(float(rec.compare_embeddings(embeddings[a], embeddings[b])))
        impostor_labels.append(f"enrolled_{targets[a]}_vs_unknown_{targets[b]}")
        imp_live.append(img_live_scores[b])

    # Liveness test: bona fide faces vs simulated printed photo blur & screen moire spoofs
    live_preds: List[float] = img_live_scores[:120]
    spoof_preds: List[float] = []
    for idx in range(120):
        bgr = cv2.cvtColor(cv2.resize(images[idx], (160, 160), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        blurred = cv2.GaussianBlur(bgr, (7, 7), 2.2)
        washed = cv2.convertScaleAbs(blurred, alpha=0.72, beta=30)
        if idx % 2 == 1:
            # Screen replay moire + contrast compression
            yy, xx = np.indices((160, 160))
            moire = (12.0 * np.sin(2.0 * np.pi * xx / 4.0)).astype(np.float32)
            spoof_img = np.clip(washed.astype(np.float32) + moire[:, :, None], 0, 255).astype(np.uint8)
        else:
            # Printed photo low-pass blur + matte contrast wash
            spoof_img = washed
        spoof_preds.append(float(tex.check(spoof_img)["confidence"]))

    eer_val, eer_thresh = compute_eer(genuine_scores, impostor_scores)

    ablation = _run_liveness_ablation(
        genuine_scores, impostor_scores, gen_live, imp_live,
        spoof_preds, live_preds, eer_thresh, liveness_threshold,
    )
    hw_stats = _collect_hardware_stats(rec_latencies, live_latencies)
    err_analysis = _build_error_analysis(
        genuine_scores, impostor_scores, spoof_preds, live_preds,
        eer_thresh, liveness_threshold, genuine_labels, impostor_labels,
    )

    payload = {
        "genuine_scores": genuine_scores,
        "impostor_scores": impostor_scores,
        "spoof_preds": spoof_preds,
        "live_preds": live_preds,
        "threshold": eer_thresh,
        "liveness_threshold": liveness_threshold,
        "num_thresholds": num_thresholds,
        "ablation": ablation,
        "results_by_condition": {
            "without_liveness": ablation["without_liveness"],
            "with_liveness": ablation["with_liveness"],
        },
        "metadata": {
            "dataset": "AT&T Olivetti Faces (40 identities, 32 enrolled + 8 open-set unknown)",
            "recognizer_backend": f"utils.FaceRecognizer({model_type})",
            "liveness_backend": "utils.TextureLivenessDetector(LBP+FFT)",
            "hardware_and_latency": hw_stats,
            "error_analysis": err_analysis,
            "eer_at_run": float(eer_val),
        },
    }
    summary = generate_full_report(payload, save_dir=str(results_dir))
    print_results_table(summary)
    return summary


def print_results_table(summary: Dict[str, Any]) -> None:
    """Print a formatted evaluation, latency, error-analysis, and ablation table."""
    rec = summary.get("recognition", {})
    cls = summary.get("classification", {})
    live = summary.get("liveness", {})
    ablation = summary.get("ablation", {})
    meta = summary.get("metadata", {})

    sep = "=" * 72
    thin = "-" * 72
    print(f"\n{sep}")
    print("FACE RECOGNITION ATTENDANCE SYSTEM — EVALUATION REPORT")
    print(sep)
    if meta:
        print(f"  Recognizer : {meta.get('recognizer_backend', 'N/A')}")
        print(f"  Liveness   : {meta.get('liveness_backend', 'N/A')}")
        hw = meta.get("hardware_and_latency", {})
        if hw:
            print(
                f"  Latency    : Rec {hw.get('recognition_mean_ms', 0):.1f} ms (p95 {hw.get('recognition_p95_ms', 0):.1f} ms) "
                f"| Live {hw.get('liveness_mean_ms', 0):.1f} ms | RSS {hw.get('peak_rss_mb', 0):.1f} MB "
                f"| Models {hw.get('model_footprint_mb', 0):.1f} MB"
            )
        print(thin)

    if rec:
        print("Recognition & Verification Metrics:")
        print(f"  {'Genuine Pairs':<30} {rec.get('num_genuine', 0)}")
        print(f"  {'Impostor Pairs':<30} {rec.get('num_impostor', 0)}")
        print(f"  {'ROC AUC':<30} {rec.get('roc_auc', 0.0):.4f}")
        print(f"  {'EER':<30} {rec.get('eer', 0.0):.4f}")
        print(f"  {'EER Threshold':<30} {rec.get('eer_threshold', 0.0):.4f}")
        print(f"  {'FAR @ Operating Thr':<30} {rec.get('far_at_threshold', 0.0):.4f}")
        print(f"  {'FRR @ Operating Thr':<30} {rec.get('frr_at_threshold', 0.0):.4f}")

    if cls:
        print(thin)
        print("Open-Set Identification Metrics (at Operating Threshold):")
        print(f"  {'Accuracy':<30} {cls.get('accuracy', 0.0):.4f}")
        print(f"  {'Precision':<30} {cls.get('precision', 0.0):.4f}")
        print(f"  {'Recall':<30} {cls.get('recall', 0.0):.4f}")
        print(f"  {'F1 Score':<30} {cls.get('f1', 0.0):.4f}")

    if live:
        print(thin)
        print("Liveness / Presentation Attack Detection (PAD):")
        print(f"  {'Spoof Samples':<30} {live.get('num_spoof', 0)}")
        print(f"  {'Live Samples':<30} {live.get('num_live', 0)}")
        print(f"  {'APCER':<30} {live.get('apcer', 0.0):.4f}")
        print(f"  {'BPCER':<30} {live.get('bpcer', 0.0):.4f}")
        print(f"  {'ACER':<30} {live.get('acer', 0.0):.4f}")

    if ablation and "without_liveness" in ablation and "with_liveness" in ablation:
        wo = ablation["without_liveness"]
        wi = ablation["with_liveness"]
        print(thin)
        print("Ablation Study: Recognition Only vs. Recognition + Liveness")
        print(f"  {'Metric':<26} {'Without Liveness':>18} {'With Liveness':>18}")
        print(f"  {'-' * 26} {'-' * 18} {'-' * 18}")
        for label, key in [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1 Score", "f1"),
            ("FAR", "far"),
            ("FRR", "frr"),
            ("APCER (Spoof Pass)", "apcer"),
            ("BPCER (Live Reject)", "bpcer"),
            ("Spoof Rejection Rate", "spoof_rejection_rate"),
        ]:
            print(f"  {label:<26} {wo.get(key, 0.0):>18.4f} {wi.get(key, 0.0):>18.4f}")

    artifacts = summary.get("artifacts", {})
    if artifacts:
        print(thin)
        print("Saved Artifacts:")
        for name, path in artifacts.items():
            print(f"  {name:<26} {path}")
    print(f"{sep}\n")


def run_evaluation(
    test_dir: Union[str, Path] = PROJECT_ROOT / "data" / "test",
    results_dir: Union[str, Path] = PROJECT_ROOT / "evaluation" / "results",
    liveness_threshold: float = Config.TEXTURE_THRESHOLD,
    num_thresholds: int = 100,
    model_type: str = Config.RECOGNITION_MODEL,
    recognizer: Optional[RecognizerFn] = None,
    liveness_detector: Optional[LivenessFn] = None,
    synthetic: bool = False,
) -> Dict[str, Any]:
    """Run full face recognition and liveness evaluation pipeline."""
    rec_latencies: List[float] = []
    live_latencies: List[float] = []
    genuine_labels: Optional[List[str]] = None
    impostor_labels: Optional[List[str]] = None
    spoof_labels: Optional[List[str]] = None
    live_labels: Optional[List[str]] = None

    if synthetic:
        scores = _generate_synthetic_scores()
        genuine_scores = scores["genuine_scores"]
        impostor_scores = scores["impostor_scores"]
        spoof_preds = scores["spoof_preds"]
        live_preds = scores["live_preds"]
        genuine_liveness = scores["genuine_liveness"]
        impostor_liveness = scores["impostor_liveness"]
        rec_backend = "synthetic_benchmark"
        live_backend = "synthetic_benchmark"
    else:
        dataset = load_test_data(test_dir)
        missing_parts = [k for k, v in dataset.items() if len(v) == 0]
        if missing_parts:
            raise FileNotFoundError(
                f"Test data missing or empty in '{test_dir}' for: {', '.join(missing_parts)}. "
                "Expected subdirectories: genuine/, impostor/, spoof/, live/."
            )

        if recognizer is None:
            recognizer, rec_backend, rec_latencies = build_project_recognizer(model_type=model_type)
        else:
            rec_backend = "custom_recognizer"

        if liveness_detector is None:
            liveness_detector, live_backend, live_latencies = build_project_liveness_detector(
                texture_threshold=liveness_threshold
            )
        else:
            live_backend = "custom_liveness_detector"

        genuine_scores = [float(recognizer(p1, p2)) for p1, p2 in dataset["genuine_pairs"]]
        impostor_scores = [float(recognizer(p1, p2)) for p1, p2 in dataset["impostor_pairs"]]
        spoof_preds = [float(liveness_detector(p)) for p in dataset["spoof_images"]]
        live_preds = [float(liveness_detector(p)) for p in dataset["live_images"]]
        genuine_liveness = [float(liveness_detector(p2)) for _, p2 in dataset["genuine_pairs"]]
        impostor_liveness = [float(liveness_detector(p2)) for _, p2 in dataset["impostor_pairs"]]

        genuine_labels = [f"{p1.name} vs {p2.name}" for p1, p2 in dataset["genuine_pairs"]]
        impostor_labels = [f"{p1.name} vs {p2.name}" for p1, p2 in dataset["impostor_pairs"]]
        spoof_labels = [p.name for p in dataset["spoof_images"]]
        live_labels = [p.name for p in dataset["live_images"]]

    compute_far_frr(genuine_scores, impostor_scores, num_thresholds=num_thresholds)
    eer_val, eer_thresh = compute_eer(genuine_scores, impostor_scores)

    ablation = _run_liveness_ablation(
        genuine_scores=genuine_scores,
        impostor_scores=impostor_scores,
        genuine_liveness=genuine_liveness,
        impostor_liveness=impostor_liveness,
        spoof_preds=spoof_preds,
        live_preds=live_preds,
        rec_threshold=eer_thresh,
        liveness_threshold=liveness_threshold,
    )

    hw_stats = _collect_hardware_stats(rec_latencies, live_latencies)
    err_analysis = _build_error_analysis(
        genuine_scores, impostor_scores, spoof_preds, live_preds,
        eer_thresh, liveness_threshold,
        genuine_labels, impostor_labels, spoof_labels, live_labels,
    )

    results_payload: Dict[str, Any] = {
        "genuine_scores": genuine_scores,
        "impostor_scores": impostor_scores,
        "spoof_preds": spoof_preds,
        "live_preds": live_preds,
        "threshold": eer_thresh,
        "liveness_threshold": liveness_threshold,
        "num_thresholds": num_thresholds,
        "ablation": ablation,
        "results_by_condition": {
            "without_liveness": ablation["without_liveness"],
            "with_liveness": ablation["with_liveness"],
        },
        "metadata": {
            "test_dir": str(test_dir),
            "results_dir": str(results_dir),
            "recognizer_backend": rec_backend,
            "liveness_backend": live_backend,
            "hardware_and_latency": hw_stats,
            "error_analysis": err_analysis,
            "eer_at_run": float(eer_val),
        },
    }

    groups_file = Path(test_dir) / "demographic_groups.json"
    if not synthetic and groups_file.is_file():
        with open(groups_file, "r", encoding="utf-8") as f:
            results_payload["results_by_group"] = json.load(f)

    summary = generate_full_report(results_payload, save_dir=str(results_dir))
    if "robustness" not in summary:
        summary["robustness"] = robustness_report(results_payload["results_by_condition"])
    if "results_by_group" in results_payload and "fairness" not in summary:
        summary["fairness"] = fairness_report(results_payload["results_by_group"])

    print_results_table(summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate face recognition and anti-spoofing attendance pipeline."
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "test",
        help="Path to test dataset directory (genuine/, impostor/, spoof/, live/).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "results",
        help="Output directory for evaluation plots and JSON summary.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="arcface",
        choices=["arcface", "lbph"],
        help="Recognition backend to evaluate.",
    )
    parser.add_argument(
        "--compare-models",
        action="store_true",
        help="Compare ArcFace vs LBPH side by side (on --test-dir or --benchmark-olivetti).",
    )
    parser.add_argument(
        "--liveness-threshold",
        type=float,
        default=Config.TEXTURE_THRESHOLD,
        help="Liveness decision threshold.",
    )
    parser.add_argument("--num-thresholds", type=int, default=100)
    parser.add_argument(
        "--benchmark-olivetti",
        action="store_true",
        help="Run evaluation on the public AT&T Olivetti Faces dataset (40 subjects).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run dry-run verification with synthetic scores.",
    )
    args = parser.parse_args(argv)

    try:
        if args.compare_models:
            models = ["arcface", "lbph"]
            comparison: Dict[str, Any] = {}
            for m in models:
                sub_dir = args.results_dir / m
                if args.benchmark_olivetti:
                    comparison[m] = _run_olivetti_benchmark(
                        model_type=m,
                        liveness_threshold=args.liveness_threshold,
                        num_thresholds=args.num_thresholds,
                        results_dir=sub_dir,
                    )
                else:
                    comparison[m] = run_evaluation(
                        test_dir=args.test_dir,
                        results_dir=sub_dir,
                        liveness_threshold=args.liveness_threshold,
                        num_thresholds=args.num_thresholds,
                        model_type=m,
                        synthetic=args.synthetic,
                    )
            print("=== MODEL COMPARISON SUMMARY (ArcFace vs LBPH) ===")
            for m, s in comparison.items():
                r = s.get("recognition", {})
                hw = s.get("metadata", {}).get("hardware_and_latency", {})
                print(
                    f"  {m.upper():<8} | AUC={r.get('roc_auc', 0):.4f} | EER={r.get('eer', 0):.4f} "
                    f"| FAR={r.get('far_at_threshold', 0):.4f} | FRR={r.get('frr_at_threshold', 0):.4f} "
                    f"| Mean Latency={hw.get('recognition_mean_ms', 0):.1f} ms"
                )
            return 0

        if args.benchmark_olivetti:
            _run_olivetti_benchmark(
                model_type=args.model,
                liveness_threshold=args.liveness_threshold,
                num_thresholds=args.num_thresholds,
                results_dir=args.results_dir,
            )
            return 0

        run_evaluation(
            test_dir=args.test_dir,
            results_dir=args.results_dir,
            liveness_threshold=args.liveness_threshold,
            num_thresholds=args.num_thresholds,
            model_type=args.model,
            synthetic=args.synthetic,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print(
            "Tip: Populate data/test/{genuine,impostor,spoof,live}, or pass --benchmark-olivetti or --synthetic.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
