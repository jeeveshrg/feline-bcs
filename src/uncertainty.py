"""Uncertainty quantification and calibration utilities.

Two complementary signals are used:

* **Label-model confidence** — the Gemini-reported confidence (1-9) attached
  to each weak label. It describes how sure the *labeler* was, and is used to
  down-weight noisy labels during training and to report an image-level
  "how gradeable is this photo" score.
* **Predictive uncertainty** — derived from the classifier's group
  probabilities at inference: max-probability confidence and normalized
  Shannon entropy. This is what drives the reject option in the demo.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Predictive uncertainty from probabilities
# --------------------------------------------------------------------------
def predictive_entropy(probs: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Shannon entropy of each probability row.

    With `normalize=True` the result is divided by log(n_classes) so it lands
    in [0, 1] (1 = maximally uncertain / uniform).
    """
    probs = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    ent = -np.sum(probs * np.log(probs), axis=-1)
    if normalize:
        ent = ent / np.log(probs.shape[-1])
    return ent


def confidence_from_probs(probs: np.ndarray) -> np.ndarray:
    """Max-probability confidence for each row."""
    return np.max(np.asarray(probs, dtype=float), axis=-1)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------
def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray,
                               n_bins: int = 10):
    """Expected Calibration Error (ECE) for multiclass predictions.

    Returns (ece, bins) where `bins` is a list of per-bin dicts suitable for
    plotting a reliability diagram.
    """
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true)
    conf = confidence_from_probs(probs)
    pred = np.argmax(probs, axis=-1)
    correct = (pred == y_true).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        count = int(mask.sum())
        if count == 0:
            bins.append({"lo": lo, "hi": hi, "count": 0,
                         "accuracy": np.nan, "confidence": np.nan})
            continue
        acc = correct[mask].mean()
        avg_conf = conf[mask].mean()
        ece += (count / n) * abs(acc - avg_conf)
        bins.append({"lo": lo, "hi": hi, "count": count,
                     "accuracy": acc, "confidence": avg_conf})
    return ece, bins


# --------------------------------------------------------------------------
# Confidence-vs-error and rejection curves
# --------------------------------------------------------------------------
def confidence_vs_error(uncertainty: np.ndarray, errors: np.ndarray,
                        n_bins: int = 10):
    """Bin by an uncertainty score and report mean error per bin.

    `uncertainty` is any "higher = less sure" score (e.g. entropy, or
    1 - confidence). `errors` is a per-example error (abs error for
    regression, 0/1 for classification). A well-behaved model shows error
    rising with uncertainty.
    """
    uncertainty = np.asarray(uncertainty, dtype=float)
    errors = np.asarray(errors, dtype=float)
    order = np.argsort(uncertainty)
    u_sorted = uncertainty[order]
    e_sorted = errors[order]
    splits = np.array_split(np.arange(len(u_sorted)), n_bins)
    out = []
    for idx in splits:
        if len(idx) == 0:
            continue
        out.append({
            "mean_uncertainty": float(u_sorted[idx].mean()),
            "mean_error": float(e_sorted[idx].mean()),
            "count": int(len(idx)),
        })
    return out


def rejection_curve(uncertainty: np.ndarray, errors: np.ndarray,
                    n_points: int = 20):
    """Risk-coverage (rejection) curve.

    Sort by ascending uncertainty and, for each coverage level (fraction of
    the most-confident predictions retained), report the mean error over the
    retained set. Returns dict with arrays: coverage, risk, threshold.
    """
    uncertainty = np.asarray(uncertainty, dtype=float)
    errors = np.asarray(errors, dtype=float)
    order = np.argsort(uncertainty)
    e_sorted = errors[order]
    u_sorted = uncertainty[order]
    n = len(e_sorted)

    coverages = np.linspace(1.0 / n_points, 1.0, n_points)
    cov_out, risk_out, thr_out = [], [], []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        cov_out.append(k / n)
        risk_out.append(float(e_sorted[:k].mean()))
        thr_out.append(float(u_sorted[k - 1]))
    return {
        "coverage": np.array(cov_out),
        "risk": np.array(risk_out),
        "threshold": np.array(thr_out),
    }


def should_reject(probs: np.ndarray, confidence_threshold: float = 0.55,
                  entropy_threshold: float = 0.85) -> np.ndarray:
    """Boolean reject mask: reject when the model is not confident enough."""
    conf = confidence_from_probs(probs)
    ent = predictive_entropy(probs, normalize=True)
    return (conf < confidence_threshold) | (ent > entropy_threshold)
