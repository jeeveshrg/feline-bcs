"""Evaluation: regression, grouped classification, ordinal, and uncertainty.

All metrics required by the project spec live here so the notebooks and the
CLI share one implementation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .train import compute_or_load_embeddings, load_bundle
from .uncertainty import (
    confidence_from_probs,
    confidence_vs_error,
    expected_calibration_error,
    predictive_entropy,
    rejection_curve,
)
from .utils import GROUP_NAMES, GROUP_TO_INDEX, get_logger

logger = get_logger()


# --------------------------------------------------------------------------
# Metric blocks
# --------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(y_pred - y_true)))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    within1 = float(np.mean(np.abs(np.rint(y_pred) - y_true) <= 1))
    return {"mae": mae, "rmse": rmse, "within_1_accuracy": within1}


def classification_metrics(y_true, y_pred, labels=None) -> dict:
    from sklearn.metrics import (
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        recall_score,
    )

    if labels is None:
        labels = list(range(len(GROUP_NAMES)))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    per_class = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "per_class_recall": {GROUP_NAMES[i]: float(per_class[i]) for i in range(len(labels))},
        "confusion_matrix": cm.tolist(),
        "labels": [GROUP_NAMES[i] for i in labels],
    }


def ordinal_metrics(y_true, y_pred) -> dict:
    """Quadratic weighted kappa on the 1-9 scale (rounded predictions)."""
    from sklearn.metrics import cohen_kappa_score

    yt = np.rint(np.asarray(y_true, dtype=float)).astype(int)
    yp = np.clip(np.rint(np.asarray(y_pred, dtype=float)), 1, 9).astype(int)
    qwk = float(cohen_kappa_score(yt, yp, weights="quadratic", labels=list(range(1, 10))))
    return {"quadratic_weighted_kappa": qwk}


def uncertainty_metrics(probs, y_group_true, abs_score_error) -> dict:
    probs = np.asarray(probs, dtype=float)
    y_group_true = np.asarray(y_group_true)
    conf = confidence_from_probs(probs)
    ent = predictive_entropy(probs, normalize=True)
    pred = np.argmax(probs, axis=-1)
    class_error = (pred != y_group_true).astype(float)

    ece, bins = expected_calibration_error(probs, y_group_true, n_bins=10)
    return {
        "expected_calibration_error": float(ece),
        "reliability_bins": bins,
        # error vs entropy (classification 0/1 error)
        "confidence_vs_error": confidence_vs_error(ent, class_error, n_bins=10),
        # rejection on classification error, ranked by entropy
        "rejection_curve_classification": {
            k: v.tolist() for k, v in rejection_curve(ent, class_error).items()
        },
        # rejection on absolute score error, ranked by (1 - confidence)
        "rejection_curve_regression": {
            k: v.tolist() for k, v in rejection_curve(1.0 - conf, abs_score_error).items()
        },
        "mean_confidence": float(conf.mean()),
        "mean_entropy": float(ent.mean()),
    }


# --------------------------------------------------------------------------
# End-to-end evaluation of a trained bundle
# --------------------------------------------------------------------------
def predict_bundle(bundle, df):
    """Run a bundle over `df`. Returns (df_valid, y_score_pred, group_probs)."""
    X, mask = compute_or_load_embeddings(df, model_name=bundle["clip_model"])
    df = df[mask].reset_index(drop=True)
    X = X[mask]
    Xs = bundle["scaler"].transform(X)
    y_score_pred = bundle["regressor"].predict(Xs)

    proba = bundle["classifier"].predict_proba(Xs)
    # Re-order columns into canonical group order (0..3)
    class_order = bundle.get("class_order", list(bundle["classifier"].classes_))
    probs = np.zeros((len(Xs), len(GROUP_NAMES)))
    for col, cls in enumerate(class_order):
        probs[:, cls] = proba[:, col]
    return df, y_score_pred, probs


def evaluate_bundle(bundle, df) -> dict:
    df, y_score_pred, probs = predict_bundle(bundle, df)
    y_score_true = df["bcs_score"].to_numpy(dtype=float)
    y_group_true = df["bcs_group"].map(GROUP_TO_INDEX).to_numpy()
    y_group_pred = np.argmax(probs, axis=-1)
    abs_err = np.abs(np.rint(y_score_pred) - y_score_true)

    return {
        "n": int(len(df)),
        "regression": regression_metrics(y_score_true, y_score_pred),
        "classification": classification_metrics(y_group_true, y_group_pred),
        "ordinal": ordinal_metrics(y_score_true, y_score_pred),
        "uncertainty": uncertainty_metrics(probs, y_group_true, abs_err),
    }


def print_report(metrics: dict) -> None:
    r, c, o, u = (metrics["regression"], metrics["classification"],
                  metrics["ordinal"], metrics["uncertainty"])
    print(f"\n=== FelineBCS evaluation (n={metrics['n']}) ===")
    print("Regression:")
    print(f"  MAE                 {r['mae']:.3f}")
    print(f"  RMSE                {r['rmse']:.3f}")
    print(f"  within-1 accuracy   {r['within_1_accuracy']:.3f}")
    print("Grouped classification:")
    print(f"  macro-F1            {c['macro_f1']:.3f}")
    print(f"  balanced accuracy   {c['balanced_accuracy']:.3f}")
    for g, v in c["per_class_recall"].items():
        print(f"  recall[{g:<11}] {v:.3f}")
    print("Ordinal:")
    print(f"  quadratic weighted kappa   {o['quadratic_weighted_kappa']:.3f}")
    print("Uncertainty:")
    print(f"  expected calibration error {u['expected_calibration_error']:.3f}")
    print(f"  mean confidence            {u['mean_confidence']:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a FelineBCS bundle")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--metadata", required=True,
                        help="processed metadata to evaluate on (e.g. held-out test)")
    args = parser.parse_args()

    import pandas as pd

    bundle = load_bundle(args.bundle)
    df = pd.read_csv(args.metadata)
    if "test_md5" in bundle:
        df = df[df["md5"].isin(set(bundle["test_md5"]))].reset_index(drop=True)
    metrics = evaluate_bundle(bundle, df)
    print_report(metrics)


if __name__ == "__main__":
    main()
