"""Baseline training: CLIP embeddings + linear heads.

Two heads share one frozen CLIP backbone:

* **Ridge regressor** -> continuous BCS score (1-9), the ordinal target.
* **Logistic regression** -> 4-way body-condition group, giving calibrated
  class probabilities for the uncertainty / reject logic.

Optionally, label-model confidence is used as a per-sample weight so that
low-confidence weak labels influence the fit less.

The trained artifacts are bundled into a single joblib file consumed by
`evaluate.py` and `predict.py`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from .data import (
    build_processed_metadata,
    load_processed_metadata,
    stratified_split,
)
from .preprocessing import DEFAULT_CLIP_MODEL, embed_paths
from .utils import (
    GROUP_NAMES,
    GROUP_TO_INDEX,
    MODELS_DIR,
    PROCESSED_METADATA,
    RAW_DATA_DIR,
    get_logger,
    set_seed,
)

logger = get_logger()

MODEL_BUNDLE_PATH = MODELS_DIR / "baseline_clip.joblib"
EMBED_CACHE_PATH = MODELS_DIR / "clip_embeddings.npz"


def _confidence_weights(confidence, floor: float = 0.2) -> np.ndarray:
    """Map label-model confidence (1-9) to sample weights in [floor, 1]."""
    c = np.asarray(confidence, dtype=float)
    if np.all(np.isnan(c)):
        return np.ones(len(c))
    c = np.nan_to_num(c, nan=np.nanmedian(c))
    w = (c - 1.0) / 8.0            # -> [0, 1]
    return floor + (1.0 - floor) * w


def compute_or_load_embeddings(df, model_name=DEFAULT_CLIP_MODEL,
                               cache_path=EMBED_CACHE_PATH, batch_size=64):
    """Embed every image in `df` (keyed by md5), caching to disk.

    Returns (embeddings, valid_mask) aligned to `df` rows.
    """
    cache_path = Path(cache_path)
    cache = {}
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        cache = {k: data[k] for k in data.files}
        logger.info("Loaded %d cached embeddings", len(cache))

    md5s = df["md5"].tolist()
    paths = df["image_path"].tolist()
    todo_idx = [i for i, m in enumerate(md5s) if m not in cache]
    if todo_idx:
        todo_paths = [paths[i] for i in todo_idx]
        emb, mask = embed_paths(todo_paths, model_name=model_name, batch_size=batch_size)
        j = 0
        for i, ok in zip(todo_idx, mask):
            if ok:
                cache[md5s[i]] = emb[j]
                j += 1
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **cache)
        logger.info("Cached %d new embeddings -> %s", int(mask.sum()), cache_path)

    dim = next(iter(cache.values())).shape[0] if cache else 512
    valid_mask = np.array([m in cache for m in md5s])
    X = np.stack([cache[m] if m in cache else np.zeros(dim, np.float32) for m in md5s])
    return X.astype(np.float32), valid_mask


def train_baseline(df_train, df_val=None, model_name=DEFAULT_CLIP_MODEL,
                   use_confidence_weights=True, ridge_alpha=10.0, logreg_C=1.0):
    """Fit the Ridge + Logistic heads on CLIP features. Returns a bundle dict."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    X, mask = compute_or_load_embeddings(df_train, model_name=model_name)
    df_train = df_train[mask].reset_index(drop=True)
    X = X[mask]
    if len(X) == 0:
        raise RuntimeError("No embeddings produced — are the images downloaded?")

    y_score = df_train["bcs_score"].to_numpy(dtype=float)
    y_group = df_train["bcs_group"].map(GROUP_TO_INDEX).to_numpy()

    sample_weight = None
    if use_confidence_weights and "confidence" in df_train:
        sample_weight = _confidence_weights(df_train["confidence"])

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    logger.info("Fitting Ridge regressor (n=%d)", len(Xs))
    reg = Ridge(alpha=ridge_alpha)
    reg.fit(Xs, y_score, sample_weight=sample_weight)

    logger.info("Fitting Logistic classifier (n=%d, %d classes)", len(Xs), len(set(y_group)))
    clf = LogisticRegression(C=logreg_C, max_iter=2000, class_weight="balanced")
    clf.fit(Xs, y_group, sample_weight=sample_weight)

    bundle = {
        "scaler": scaler,
        "regressor": reg,
        "classifier": clf,
        "group_names": GROUP_NAMES,
        "clip_model": model_name,
        "class_order": list(clf.classes_),
    }

    if df_val is not None and len(df_val):
        from .evaluate import evaluate_bundle
        metrics = evaluate_bundle(bundle, df_val)
        logger.info("Validation: MAE=%.3f  within1=%.3f  macroF1=%.3f  QWK=%.3f",
                    metrics["regression"]["mae"],
                    metrics["regression"]["within_1_accuracy"],
                    metrics["classification"]["macro_f1"],
                    metrics["ordinal"]["quadratic_weighted_kappa"])
    return bundle


def save_bundle(bundle, path=MODEL_BUNDLE_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    logger.info("Saved model bundle -> %s", path)
    return path


def load_bundle(path=MODEL_BUNDLE_PATH):
    return joblib.load(path)


def main():
    parser = argparse.ArgumentParser(description="Train FelineBCS baseline")
    parser.add_argument("--metadata", default=str(PROCESSED_METADATA),
                        help="processed_metadata.csv (built from raw data if missing)")
    parser.add_argument("--data-dir", default=str(RAW_DATA_DIR))
    parser.add_argument("--out", default=str(MODEL_BUNDLE_PATH))
    parser.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--no-conf-weights", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    meta_path = Path(args.metadata)
    if meta_path.exists():
        df = load_processed_metadata(meta_path)
    else:
        logger.info("No processed metadata found; building from %s", args.data_dir)
        df = build_processed_metadata(args.data_dir, require_images=True)

    train_df, val_df, test_df = stratified_split(df, seed=args.seed)
    logger.info("Split: train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df))

    bundle = train_baseline(
        train_df, val_df, model_name=args.clip_model,
        use_confidence_weights=not args.no_conf_weights,
    )
    bundle["test_md5"] = test_df["md5"].tolist()  # remember the held-out set
    save_bundle(bundle, args.out)


if __name__ == "__main__":
    main()
