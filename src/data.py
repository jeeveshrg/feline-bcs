"""Dataset download, loading, auditing, and processed-metadata construction.

The canonical FelineBCS training set is the 10,000 scored images keyed by
`id` (1..10000). Three files describe them and all join cleanly:

    dataset.csv    id, path, md5                    (image index)
    bcs_scores.csv id, bcs_primary, confidence, ... (Gemini weak labels)
    cat_db.json    id, md5, source_dir, ...         (provenance / crop meta)

`train.csv` / `eval.csv` are a *separate*, larger curation (they include dogs,
live in a different id-space, and reference images that are not part of the
10k crop folder). We surface them in the audit for transparency but the V1
pipeline builds its own splits from the 10k scored images so that every
labeled row is guaranteed to have a downloadable image.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .utils import (
    REPO_ID,
    REPO_TYPE,
    RAW_DATA_DIR,
    bcs_to_group,
    clean_source,
    get_logger,
)

logger = get_logger()

# Metadata files that are cheap to fetch and enough for the audit.
METADATA_FILES = [
    "dataset.csv",
    "bcs_scores.csv",
    "cat_db.json",
    "rejected_md5.txt",
    "eval.csv",
    "train.csv",
    "README.md",
]


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------
def download_dataset(local_dir=RAW_DATA_DIR, metadata_only=False, allow_patterns=None):
    """Download the dataset from the Hugging Face Hub via `snapshot_download`.

    Parameters
    ----------
    local_dir : path
        Where to place the snapshot.
    metadata_only : bool
        If True, fetch only CSV/JSON/TXT metadata (no images). Handy for the
        audit, which does not need pixels.
    allow_patterns : list[str] | None
        Explicit glob patterns to fetch (overrides `metadata_only`). Use e.g.
        ``["images/**"]`` to grab images.
    """
    from huggingface_hub import snapshot_download

    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    if allow_patterns is None and metadata_only:
        allow_patterns = METADATA_FILES

    logger.info("Downloading %s -> %s (patterns=%s)", REPO_ID, local_dir, allow_patterns)
    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
    )
    return Path(path)


# --------------------------------------------------------------------------
# Raw loading
# --------------------------------------------------------------------------
def _load_cat_db(data_dir: Path) -> pd.DataFrame:
    """Flatten the TinyDB cat_db.json into a DataFrame of provenance/crop meta."""
    with open(data_dir / "cat_db.json") as f:
        db = json.load(f)
    records = list(db.get("_default", db).values())
    df = pd.DataFrame(records)
    keep = [c for c in ["id", "md5", "source_dir", "body_confidence",
                        "all_limbs_visible", "area_ratio", "original_name"]
            if c in df.columns]
    return df[keep]


def load_raw_tables(data_dir=RAW_DATA_DIR) -> dict:
    """Load every raw table into a dict of DataFrames (+ rejected md5 set)."""
    data_dir = Path(data_dir)
    tables = {
        "dataset": pd.read_csv(data_dir / "dataset.csv"),
        "bcs_scores": pd.read_csv(data_dir / "bcs_scores.csv"),
        "cat_db": _load_cat_db(data_dir),
    }
    # Optional extras
    for name in ["eval", "train"]:
        fp = data_dir / f"{name}.csv"
        if fp.exists():
            tables[name] = pd.read_csv(fp)
    rej_fp = data_dir / "rejected_md5.txt"
    tables["rejected_md5"] = set(rej_fp.read_text().split()) if rej_fp.exists() else set()
    return tables


# --------------------------------------------------------------------------
# Image path resolution
# --------------------------------------------------------------------------
def build_image_index(data_dir=RAW_DATA_DIR) -> dict:
    """Map md5 -> actual image path by scanning the images/ tree.

    The dataset stores images as ``{md5}.jpg`` (sometimes under sharded
    subdirectories), so we index by md5 rather than trusting the CSV `path`
    column (which records the original build-time path).
    """
    data_dir = Path(data_dir)
    images_dir = data_dir / "images"
    index = {}
    if images_dir.exists():
        for p in images_dir.rglob("*.jpg"):
            index[p.stem] = p
    return index


# --------------------------------------------------------------------------
# Processed metadata
# --------------------------------------------------------------------------
def build_processed_metadata(data_dir=RAW_DATA_DIR, require_images=False) -> pd.DataFrame:
    """Join the canonical tables into the cleaned metadata used everywhere else.

    Columns: id, md5, image_path, bcs_score, bcs_group, confidence, breed_id,
    source. Rows with rejected md5s or missing BCS labels are dropped.
    """
    tables = load_raw_tables(data_dir)
    ds = tables["dataset"]
    bcs = tables["bcs_scores"]
    db = tables["cat_db"]

    df = ds.merge(bcs, on="id", how="left").merge(
        db[["id", "source_dir"]], on="id", how="left"
    )

    # Weak label + grouping
    df = df[df["bcs_primary"].notna()].copy()
    df["bcs_score"] = df["bcs_primary"].astype(int)
    df["bcs_group"] = df["bcs_score"].map(bcs_to_group)
    df["source"] = df["source_dir"].map(clean_source)

    # Drop images the dataset itself rejected during filtering (if any leaked in)
    rejected = tables["rejected_md5"]
    if rejected:
        df = df[~df["md5"].isin(rejected)]

    # Resolve real image paths where available. Paths are stored relative to
    # the project root so the exported metadata stays portable.
    from .utils import PROJECT_ROOT

    def _rel(p):
        try:
            return str(Path(p).resolve().relative_to(PROJECT_ROOT))
        except ValueError:
            return str(p)

    index = build_image_index(data_dir)
    if index:
        df["image_path"] = df["md5"].map(lambda m: _rel(index[m]) if m in index else "")
        if require_images:
            df = df[df["image_path"] != ""]
    else:
        # Images not downloaded: fall back to the conventional relative path.
        default_rel = _rel(Path(data_dir) / "images")
        df["image_path"] = df["md5"].map(lambda m: f"{default_rel}/{m}.jpg")

    cols = ["id", "md5", "image_path", "bcs_score", "bcs_group",
            "confidence", "breed_id", "source"]
    cols = [c for c in cols if c in df.columns]
    return df[cols].reset_index(drop=True)


def save_processed_metadata(df: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Wrote %d rows -> %s", len(df), path)
    return path


def load_processed_metadata(path) -> pd.DataFrame:
    return pd.read_csv(path)


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def stratified_split(df: pd.DataFrame, val_frac=0.15, test_frac=0.15,
                     stratify_col="bcs_group", seed=42):
    """Return (train, val, test) DataFrames stratified on `stratify_col`."""
    from sklearn.model_selection import train_test_split

    strat = df[stratify_col]
    trainval, test = train_test_split(
        df, test_size=test_frac, stratify=strat, random_state=seed
    )
    val_ratio = val_frac / (1.0 - test_frac)
    train, val = train_test_split(
        trainval, test_size=val_ratio, stratify=trainval[stratify_col],
        random_state=seed,
    )
    return (train.reset_index(drop=True),
            val.reset_index(drop=True),
            test.reset_index(drop=True))
