"""Biometric and classification evaluation metrics for face recognition attendance."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

ScoreSequence = Union[Sequence[float], np.ndarray]
LabelSequence = Union[Sequence[int], np.ndarray]


def _to_float_array(values: ScoreSequence, name: str) -> np.ndarray:
    """Convert an input sequence to a non-empty 1D float64 NumPy array."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError(f"'{name}' must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' contains non-finite values (NaN or Inf).")
    return arr


def _ensure_parent_dir(file_path: Union[str, Path]) -> Path:
    """Ensure the parent directory of a target file path exists."""
    path = Path(file_path)
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _json_default(obj: Any) -> Any:
    """Convert NumPy and Path objects into JSON-serializable Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def compute_far_frr(
    genuine_scores: ScoreSequence,
    impostor_scores: ScoreSequence,
    num_thresholds: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute False Acceptance Rate (FAR) and False Rejection Rate (FRR) across thresholds.

    Scores are assumed to represent similarity (higher means more likely genuine).
    A comparison is accepted if ``score >= threshold`` and rejected otherwise.

    Args:
        genuine_scores: Similarity scores for genuine (same-person) pairs.
        impostor_scores: Similarity scores for impostor (different-person) pairs.
        num_thresholds: Number of evenly spaced thresholds to evaluate.

    Returns:
        Tuple of ``(thresholds, far_array, frr_array)`` as 1D NumPy arrays.
    """
    if num_thresholds < 2:
        raise ValueError("num_thresholds must be at least 2.")

    genuine = _to_float_array(genuine_scores, "genuine_scores")
    impostor = _to_float_array(impostor_scores, "impostor_scores")

    min_score = float(min(genuine.min(), impostor.min()))
    max_score = float(max(genuine.max(), impostor.max()))
    thresholds = np.linspace(min_score, max_score, num_thresholds, dtype=np.float64)

    far_array = (impostor[:, None] >= thresholds[None, :]).mean(axis=0)
    frr_array = (genuine[:, None] < thresholds[None, :]).mean(axis=0)
    return thresholds, far_array, frr_array


def compute_eer(
    genuine_scores: ScoreSequence,
    impostor_scores: ScoreSequence,
) -> Tuple[float, float]:
    """Compute the Equal Error Rate (EER) and its operating threshold.

    Uses the ROC operating points and linearly interpolates the crossing where
    ``FAR == FRR``. If genuine and impostor distributions are completely separated
    (``max(impostor_scores) < min(genuine_scores)``), returns ``(0.0, midpoint)``.

    Args:
        genuine_scores: Similarity scores for genuine pairs.
        impostor_scores: Similarity scores for impostor pairs.

    Returns:
        Tuple of ``(eer_value, eer_threshold)``.
    """
    genuine = _to_float_array(genuine_scores, "genuine_scores")
    impostor = _to_float_array(impostor_scores, "impostor_scores")

    max_impostor = float(impostor.max())
    min_genuine = float(genuine.min())
    if max_impostor < min_genuine:
        return 0.0, 0.5 * (max_impostor + min_genuine)

    y_true = np.concatenate(
        [np.ones(genuine.size, dtype=np.int32), np.zeros(impostor.size, dtype=np.int32)]
    )
    y_scores = np.concatenate([genuine, impostor])

    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    frr = 1.0 - tpr
    far = fpr

    # roc_curve sets thresholds[0] to inf; clamp it to keep interpolation finite.
    finite_thresholds = thresholds.copy()
    if np.isinf(finite_thresholds[0]):
        finite_thresholds[0] = float(y_scores.max()) + 1e-6

    diff = far - frr
    exact_zeros = np.where(np.isclose(diff, 0.0, atol=1e-12))[0]
    if exact_zeros.size > 0:
        idx = int(exact_zeros[len(exact_zeros) // 2])
        return float(0.5 * (far[idx] + frr[idx])), float(finite_thresholds[idx])

    # far increases and frr decreases as threshold decreases, so diff goes from <=0 to >=0.
    for idx in range(len(diff) - 1):
        if diff[idx] <= 0.0 <= diff[idx + 1] or diff[idx] >= 0.0 >= diff[idx + 1]:
            denom = diff[idx + 1] - diff[idx]
            alpha = 0.0 if np.isclose(denom, 0.0) else -diff[idx] / denom
            alpha = float(np.clip(alpha, 0.0, 1.0))
            eer_value = float(far[idx] + alpha * (far[idx + 1] - far[idx]))
            eer_threshold = float(
                finite_thresholds[idx]
                + alpha * (finite_thresholds[idx + 1] - finite_thresholds[idx])
            )
            return eer_value, eer_threshold

    closest_idx = int(np.argmin(np.abs(diff)))
    return float(0.5 * (far[closest_idx] + frr[closest_idx])), float(
        finite_thresholds[closest_idx]
    )


def plot_roc_curve(
    genuine_scores: ScoreSequence,
    impostor_scores: ScoreSequence,
    save_path: Union[str, Path],
) -> str:
    """Plot and save the Receiver Operating Characteristic (ROC) curve.

    Args:
        genuine_scores: Similarity scores for genuine pairs.
        impostor_scores: Similarity scores for impostor pairs.
        save_path: Destination image path (e.g., ``roc_curve.png``).

    Returns:
        String path to the saved plot file.
    """
    genuine = _to_float_array(genuine_scores, "genuine_scores")
    impostor = _to_float_array(impostor_scores, "impostor_scores")
    out_path = _ensure_parent_dir(save_path)

    y_true = np.concatenate(
        [np.ones(genuine.size, dtype=np.int32), np.zeros(impostor.size, dtype=np.int32)]
    )
    y_scores = np.concatenate([genuine, impostor])

    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    roc_auc = float(auc(fpr, tpr))
    eer_val, eer_thresh = compute_eer(genuine, impostor)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2.0, label=f"ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.2, linestyle="--", label="Random")
    ax.scatter(
        [eer_val],
        [1.0 - eer_val],
        color="#d62728",
        zorder=5,
        label=f"EER = {eer_val:.4f} (thr = {eer_thresh:.3f})",
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False Acceptance Rate (FAR)")
    ax.set_ylabel("True Acceptance Rate (1 - FRR)")
    ax.set_title("Receiver Operating Characteristic (ROC) Curve")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_det_curve(
    genuine_scores: ScoreSequence,
    impostor_scores: ScoreSequence,
    save_path: Union[str, Path],
) -> str:
    """Plot and save the Detection Error Tradeoff (DET) curve on normal-deviate axes.

    Args:
        genuine_scores: Similarity scores for genuine pairs.
        impostor_scores: Similarity scores for impostor pairs.
        save_path: Destination image path (e.g., ``det_curve.png``).

    Returns:
        String path to the saved plot file.
    """
    genuine = _to_float_array(genuine_scores, "genuine_scores")
    impostor = _to_float_array(impostor_scores, "impostor_scores")
    out_path = _ensure_parent_dir(save_path)

    y_true = np.concatenate(
        [np.ones(genuine.size, dtype=np.int32), np.zeros(impostor.size, dtype=np.int32)]
    )
    y_scores = np.concatenate([genuine, impostor])

    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr

    eps = 1e-4
    far_clipped = np.clip(fpr, eps, 1.0 - eps)
    frr_clipped = np.clip(fnr, eps, 1.0 - eps)

    x_norm = norm.ppf(far_clipped)
    y_norm = norm.ppf(frr_clipped)

    eer_val, _ = compute_eer(genuine, impostor)
    eer_clipped = float(np.clip(eer_val, eps, 1.0 - eps))
    eer_coord = float(norm.ppf(eer_clipped))

    tick_probs = np.array([0.001, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95])
    tick_locs = norm.ppf(tick_probs)
    tick_labels = [f"{p * 100:g}%" for p in tick_probs]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(x_norm, y_norm, color="#2ca02c", lw=2.0, label="DET Curve")
    ax.plot(
        [tick_locs[0], tick_locs[-1]],
        [tick_locs[0], tick_locs[-1]],
        color="#7f7f7f",
        lw=1.0,
        linestyle="--",
        label="FAR = FRR",
    )
    ax.scatter(
        [eer_coord],
        [eer_coord],
        color="#d62728",
        zorder=5,
        label=f"EER = {eer_val:.4f}",
    )

    ax.set_xticks(tick_locs)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(tick_locs)
    ax.set_yticklabels(tick_labels)
    ax.set_xlim(tick_locs[0], tick_locs[-1])
    ax.set_ylim(tick_locs[0], tick_locs[-1])
    ax.set_xlabel("False Acceptance Rate (FAR)")
    ax.set_ylabel("False Rejection Rate (FRR)")
    ax.set_title("Detection Error Tradeoff (DET) Curve")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _plot_far_frr_curve(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    save_path: Union[str, Path],
    num_thresholds: int = 200,
) -> str:
    """Plot FAR and FRR curves as a function of decision threshold."""
    out_path = _ensure_parent_dir(save_path)
    thresholds, far_arr, frr_arr = compute_far_frr(
        genuine_scores, impostor_scores, num_thresholds=num_thresholds
    )
    eer_val, eer_thresh = compute_eer(genuine_scores, impostor_scores)

    fig, ax = plt.subplots(figsize=(7, 5.0))
    ax.plot(thresholds, far_arr, color="#d62728", lw=2.0, label="FAR")
    ax.plot(thresholds, frr_arr, color="#1f77b4", lw=2.0, label="FRR")
    ax.axvline(
        eer_thresh,
        color="#2ca02c",
        linestyle="--",
        lw=1.3,
        label=f"EER Threshold = {eer_thresh:.3f} (EER = {eer_val:.4f})",
    )
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Similarity Threshold")
    ax.set_ylabel("Error Rate")
    ax.set_title("FAR vs. FRR Across Decision Thresholds")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _plot_liveness_distributions(
    spoof_preds: np.ndarray,
    live_preds: np.ndarray,
    threshold: float,
    save_path: Union[str, Path],
) -> str:
    """Plot histogram of liveness scores for spoof and live samples."""
    out_path = _ensure_parent_dir(save_path)
    apcer, bpcer = compute_apcer_bpcer(spoof_preds, live_preds, threshold=threshold)

    fig, ax = plt.subplots(figsize=(7, 5.0))
    bins = np.linspace(0.0, 1.0, 26)
    ax.hist(
        spoof_preds,
        bins=bins,
        alpha=0.6,
        color="#d62728",
        label=f"Spoof (n={len(spoof_preds)})",
        density=True,
    )
    ax.hist(
        live_preds,
        bins=bins,
        alpha=0.6,
        color="#2ca02c",
        label=f"Live (n={len(live_preds)})",
        density=True,
    )
    ax.axvline(
        threshold,
        color="#111111",
        linestyle="--",
        lw=1.5,
        label=f"Threshold = {threshold:.2f} (APCER={apcer:.3f}, BPCER={bpcer:.3f})",
    )
    ax.set_xlabel("Liveness Score (higher = more likely live)")
    ax.set_ylabel("Density")
    ax.set_title("Liveness Score Distributions (Spoof vs. Live)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def compute_classification_metrics(
    y_true: LabelSequence,
    y_pred: LabelSequence,
) -> Dict[str, float]:
    """Compute precision, recall, F1 score, and accuracy.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary with keys ``precision``, ``recall``, ``f1``, and ``accuracy``.
    """
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()
    if y_t.size == 0 or y_p.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")
    if y_t.shape != y_p.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {y_t.shape}, y_pred has shape {y_p.shape}."
        )

    unique_labels = set(np.unique(y_t).tolist()) | set(np.unique(y_p).tolist())
    avg_mode = "binary" if unique_labels.issubset({0, 1}) else "weighted"

    return {
        "precision": float(precision_score(y_t, y_p, average=avg_mode, zero_division=0)),
        "recall": float(recall_score(y_t, y_p, average=avg_mode, zero_division=0)),
        "f1": float(f1_score(y_t, y_p, average=avg_mode, zero_division=0)),
        "accuracy": float(accuracy_score(y_t, y_p)),
    }


def compute_apcer_bpcer(
    spoof_preds: ScoreSequence,
    live_preds: ScoreSequence,
    threshold: float = 0.5,
) -> Tuple[float, float]:
    """Compute Presentation Attack Detection (PAD) metrics APCER and BPCER.

    Predictions represent liveness / bona fide scores (or binary labels where
    ``1`` is live and ``0`` is spoof). Samples with ``pred >= threshold`` are
    classified as bona fide (live), while ``pred < threshold`` are classified as
    presentation attacks (spoof).

    - ``APCER``: proportion of attack presentations incorrectly classified as bona fide.
    - ``BPCER``: proportion of bona fide presentations incorrectly classified as attacks.

    Args:
        spoof_preds: Liveness scores or binary predictions for spoof samples.
        live_preds: Liveness scores or binary predictions for live samples.
        threshold: Decision threshold above/at which a sample is classified as live.

    Returns:
        Tuple of ``(APCER, BPCER)``.
    """
    spoof_arr = _to_float_array(spoof_preds, "spoof_preds")
    live_arr = _to_float_array(live_preds, "live_preds")

    apcer = float(np.mean(spoof_arr >= threshold))
    bpcer = float(np.mean(live_arr < threshold))
    return apcer, bpcer


def _evaluate_bucket(data: Dict[str, Any]) -> Dict[str, Any]:
    """Extract and compute standardized biometric/classification metrics from a bucket."""
    entry: Dict[str, Any] = {}
    has_scores = "genuine_scores" in data and "impostor_scores" in data
    has_labels = "y_true" in data and "y_pred" in data
    has_liveness = "spoof_preds" in data and "live_preds" in data

    threshold = data.get("threshold")

    if has_scores:
        genuine = _to_float_array(data["genuine_scores"], "genuine_scores")
        impostor = _to_float_array(data["impostor_scores"], "impostor_scores")
        eer_val, eer_thresh = compute_eer(genuine, impostor)
        op_thresh = float(threshold) if threshold is not None else eer_thresh

        far = float(np.mean(impostor >= op_thresh))
        frr = float(np.mean(genuine < op_thresh))
        tar = float(1.0 - frr)

        entry.update(
            {
                "num_genuine": int(genuine.size),
                "num_impostor": int(impostor.size),
                "mean_genuine_score": float(genuine.mean()),
                "mean_impostor_score": float(impostor.mean()),
                "eer": float(eer_val),
                "eer_threshold": float(eer_thresh),
                "operating_threshold": op_thresh,
                "far": far,
                "frr": frr,
                "tar": tar,
            }
        )

        if not has_labels:
            y_true = np.concatenate(
                [np.ones(genuine.size, dtype=np.int32), np.zeros(impostor.size, dtype=np.int32)]
            )
            y_pred = np.concatenate(
                [
                    (genuine >= op_thresh).astype(np.int32),
                    (impostor >= op_thresh).astype(np.int32),
                ]
            )
            entry.update(compute_classification_metrics(y_true, y_pred))
            entry["selection_rate"] = float(np.mean(y_pred == 1))

    if has_labels:
        y_t = np.asarray(data["y_true"]).ravel()
        y_p = np.asarray(data["y_pred"]).ravel()
        entry.update(compute_classification_metrics(y_t, y_p))
        entry["num_samples"] = int(y_t.size)
        entry["selection_rate"] = float(np.mean(y_p == 1))

    if has_liveness:
        live_thr = float(data.get("liveness_threshold", 0.5))
        apcer, bpcer = compute_apcer_bpcer(
            data["spoof_preds"], data["live_preds"], threshold=live_thr
        )
        entry["apcer"] = apcer
        entry["bpcer"] = bpcer
        entry["acer"] = float(0.5 * (apcer + bpcer))

    # Include any precomputed numeric metrics supplied directly by the caller.
    for key, val in data.items():
        if key not in entry and isinstance(val, (int, float, np.integer, np.floating)):
            entry[key] = float(val)

    return entry


def robustness_report(results_by_condition: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Generate a structured robustness report across environmental or capture conditions.

    Each condition entry may provide ``genuine_scores`` & ``impostor_scores``,
    ``y_true`` & ``y_pred``, ``spoof_preds`` & ``live_preds``, and/or precomputed
    scalar metrics (e.g., ``accuracy``, ``eer``).

    Args:
        results_by_condition: Mapping from condition name (e.g., ``"low_light"``,
            ``"occluded"``, ``"clean"``) to its evaluation data or metrics dict.

    Returns:
        Formatted dictionary with ``per_condition`` metrics and cross-condition
        ``summary`` statistics.
    """
    if not results_by_condition:
        raise ValueError("results_by_condition must not be empty.")

    per_condition: Dict[str, Dict[str, Any]] = {}
    for condition, payload in results_by_condition.items():
        per_condition[str(condition)] = _evaluate_bucket(payload)

    accuracies = {
        c: m["accuracy"] for c, m in per_condition.items() if "accuracy" in m
    }
    eers = {c: m["eer"] for c, m in per_condition.items() if "eer" in m}

    summary: Dict[str, Any] = {"num_conditions": len(per_condition)}
    if accuracies:
        best_cond = max(accuracies, key=accuracies.get)  # type: ignore[arg-type]
        worst_cond = min(accuracies, key=accuracies.get)  # type: ignore[arg-type]
        summary["mean_accuracy"] = float(np.mean(list(accuracies.values())))
        summary["min_accuracy"] = float(accuracies[worst_cond])
        summary["max_accuracy"] = float(accuracies[best_cond])
        summary["accuracy_drop"] = float(accuracies[best_cond] - accuracies[worst_cond])
        summary["best_condition"] = best_cond
        summary["worst_condition"] = worst_cond

    if eers:
        summary["mean_eer"] = float(np.mean(list(eers.values())))
        summary["min_eer"] = float(min(eers.values()))
        summary["max_eer"] = float(max(eers.values()))

    baseline_key = next(
        (k for k in ("clean", "baseline", "normal", "default") if k in per_condition),
        None,
    )
    if baseline_key and baseline_key in accuracies:
        base_acc = accuracies[baseline_key]
        summary["baseline_condition"] = baseline_key
        summary["degradation_from_baseline"] = {
            c: float(base_acc - acc) for c, acc in accuracies.items()
        }

    return {"per_condition": per_condition, "summary": summary}


def fairness_report(results_by_group: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Generate a demographic fairness report with per-group metrics and disparate impact.

    Each group entry may provide ``y_true`` & ``y_pred``, ``genuine_scores`` &
    ``impostor_scores``, ``spoof_preds`` & ``live_preds``, and/or precomputed
    scalar metrics. Disparate impact ratio is computed as ``min_rate / max_rate``
    across groups using selection rate (or recall/accuracy when selection rate is
    unavailable).

    Args:
        results_by_group: Mapping from demographic group name to evaluation data
            or precomputed metrics.

    Returns:
        Dictionary containing ``per_group``, ``disparate_impact_ratio``,
        ``passes_four_fifths_rule``, and ``summary``.
    """
    if not results_by_group:
        raise ValueError("results_by_group must not be empty.")

    per_group: Dict[str, Dict[str, Any]] = {}
    for group, payload in results_by_group.items():
        per_group[str(group)] = _evaluate_bucket(payload)

    # Choose the primary favorable rate consistently across groups.
    rate_metric = "selection_rate"
    if not all("selection_rate" in m for m in per_group.values()):
        for candidate in ("tar", "recall", "accuracy"):
            if all(candidate in m for m in per_group.values()):
                rate_metric = candidate
                break
        else:
            rate_metric = ""

    rates: Dict[str, float] = (
        {g: float(m[rate_metric]) for g, m in per_group.items()} if rate_metric else {}
    )

    if rates:
        max_rate = max(rates.values())
        min_rate = min(rates.values())
        if max_rate == 0.0:
            disparate_impact_ratio = 1.0 if min_rate == 0.0 else 0.0
        else:
            disparate_impact_ratio = float(min_rate / max_rate)
        most_advantaged = max(rates, key=rates.get)  # type: ignore[arg-type]
        least_advantaged = min(rates, key=rates.get)  # type: ignore[arg-type]
    else:
        disparate_impact_ratio = 0.0
        most_advantaged = None
        least_advantaged = None

    accuracies = [m["accuracy"] for m in per_group.values() if "accuracy" in m]
    summary: Dict[str, Any] = {
        "num_groups": len(per_group),
        "rate_metric_used": rate_metric or None,
        "group_rates": rates,
        "most_advantaged_group": most_advantaged,
        "least_advantaged_group": least_advantaged,
    }
    if accuracies:
        summary["accuracy_gap"] = float(max(accuracies) - min(accuracies))

    return {
        "per_group": per_group,
        "disparate_impact_ratio": float(disparate_impact_ratio),
        "passes_four_fifths_rule": bool(disparate_impact_ratio >= 0.8),
        "summary": summary,
    }


def generate_full_report(results: Dict[str, Any], save_dir: Union[str, Path]) -> Dict[str, Any]:
    """Generate all biometric/PAD plots and a comprehensive JSON evaluation summary.

    Supports any subset of:
    - ``genuine_scores`` and ``impostor_scores`` -> FAR/FRR, EER, ROC, DET, threshold plot
    - ``spoof_preds`` and ``live_preds`` -> APCER, BPCER, ACER, liveness distribution plot
    - ``y_true`` and ``y_pred`` -> classification metrics
    - ``results_by_condition`` -> robustness report
    - ``results_by_group`` -> fairness report
    - ``ablation`` -> preserved in the JSON summary

    Args:
        results: Dictionary containing evaluation scores, predictions, and optional breakdowns.
        save_dir: Directory where plots and ``evaluation_summary.json`` will be saved.

    Returns:
        Structured summary dictionary including metric outputs and saved artifact paths.
    """
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "recognition": {},
        "classification": {},
        "liveness": {},
        "artifacts": {},
    }

    if "genuine_scores" in results and "impostor_scores" in results:
        genuine = _to_float_array(results["genuine_scores"], "genuine_scores")
        impostor = _to_float_array(results["impostor_scores"], "impostor_scores")
        num_thresholds = int(results.get("num_thresholds", 100))

        thresholds, far_arr, frr_arr = compute_far_frr(
            genuine, impostor, num_thresholds=num_thresholds
        )
        eer_val, eer_thresh = compute_eer(genuine, impostor)

        y_true_roc = np.concatenate(
            [np.ones(genuine.size, dtype=np.int32), np.zeros(impostor.size, dtype=np.int32)]
        )
        y_scores_roc = np.concatenate([genuine, impostor])
        fpr, tpr, _ = roc_curve(y_true_roc, y_scores_roc, pos_label=1)
        roc_auc = float(auc(fpr, tpr))

        op_threshold = float(results.get("threshold", eer_thresh))
        far_op = float(np.mean(impostor >= op_threshold))
        frr_op = float(np.mean(genuine < op_threshold))

        roc_path = plot_roc_curve(genuine, impostor, out_dir / "roc_curve.png")
        det_path = plot_det_curve(genuine, impostor, out_dir / "det_curve.png")
        far_frr_path = _plot_far_frr_curve(
            genuine, impostor, out_dir / "far_frr_curve.png", num_thresholds=num_thresholds
        )

        summary["artifacts"]["roc_curve"] = roc_path
        summary["artifacts"]["det_curve"] = det_path
        summary["artifacts"]["far_frr_curve"] = far_frr_path

        summary["recognition"] = {
            "num_genuine": int(genuine.size),
            "num_impostor": int(impostor.size),
            "eer": float(eer_val),
            "eer_threshold": float(eer_thresh),
            "roc_auc": roc_auc,
            "operating_threshold": op_threshold,
            "far_at_threshold": far_op,
            "frr_at_threshold": frr_op,
            "tar_at_threshold": float(1.0 - frr_op),
            "genuine_score_mean": float(genuine.mean()),
            "genuine_score_std": float(genuine.std()),
            "impostor_score_mean": float(impostor.mean()),
            "impostor_score_std": float(impostor.std()),
            "num_thresholds": num_thresholds,
            "threshold_sweep_sample": {
                "min_threshold": float(thresholds[0]),
                "max_threshold": float(thresholds[-1]),
                "far_min": float(far_arr.min()),
                "far_max": float(far_arr.max()),
                "frr_min": float(frr_arr.min()),
                "frr_max": float(frr_arr.max()),
            },
        }

        if "y_true" not in results and "y_pred" not in results:
            y_pred_auto = np.concatenate(
                [
                    (genuine >= op_threshold).astype(np.int32),
                    (impostor >= op_threshold).astype(np.int32),
                ]
            )
            summary["classification"] = compute_classification_metrics(
                y_true_roc, y_pred_auto
            )

    if "y_true" in results and "y_pred" in results:
        summary["classification"] = compute_classification_metrics(
            results["y_true"], results["y_pred"]
        )

    if "spoof_preds" in results and "live_preds" in results:
        spoof_arr = _to_float_array(results["spoof_preds"], "spoof_preds")
        live_arr = _to_float_array(results["live_preds"], "live_preds")
        live_threshold = float(results.get("liveness_threshold", 0.5))

        apcer, bpcer = compute_apcer_bpcer(
            spoof_arr, live_arr, threshold=live_threshold
        )
        liveness_plot_path = _plot_liveness_distributions(
            spoof_arr, live_arr, live_threshold, out_dir / "liveness_distributions.png"
        )
        summary["artifacts"]["liveness_distributions"] = liveness_plot_path
        summary["liveness"] = {
            "num_spoof": int(spoof_arr.size),
            "num_live": int(live_arr.size),
            "threshold": live_threshold,
            "apcer": float(apcer),
            "bpcer": float(bpcer),
            "acer": float(0.5 * (apcer + bpcer)),
            "spoof_score_mean": float(spoof_arr.mean()),
            "live_score_mean": float(live_arr.mean()),
        }

    if "results_by_condition" in results and results["results_by_condition"]:
        summary["robustness"] = robustness_report(results["results_by_condition"])

    if "results_by_group" in results and results["results_by_group"]:
        summary["fairness"] = fairness_report(results["results_by_group"])

    if "ablation" in results:
        summary["ablation"] = results["ablation"]

    if "metadata" in results:
        summary["metadata"] = results["metadata"]

    json_path = out_dir / "evaluation_summary.json"
    summary["artifacts"]["summary_json"] = str(json_path)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)

    return summary
