"""Shared constants and small helpers for FelineBCS.

Everything that multiple modules need to agree on lives here: the
BCS -> group mapping, the human-readable source names, project paths,
and the mandatory responsible-use disclaimer.
"""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path

# --------------------------------------------------------------------------
# Responsible-use disclaimer.
#
# This string is the single source of truth for the caveat that must appear
# in the README, the Streamlit app, the model card, the limitations report,
# and every demo prediction. Import it; do not re-type it.
# --------------------------------------------------------------------------
DISCLAIMER = (
    "This is a research/triage estimate trained on weak model-generated "
    "labels. It is not veterinary advice, diagnosis, or a substitute for "
    "professional evaluation."
)

# --------------------------------------------------------------------------
# Dataset identity
# --------------------------------------------------------------------------
REPO_ID = "vhboyr/cat_bcs_10k"
REPO_TYPE = "dataset"

# --------------------------------------------------------------------------
# Project paths (repo-relative, resolved from this file's location)
# --------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "cat_bcs_10k"
PROCESSED_METADATA = DATA_DIR / "processed_metadata.csv"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
REPORTS_DIR = PROJECT_ROOT / "reports"

# --------------------------------------------------------------------------
# BCS grouping.
#
# The 9-point clinical scale is collapsed into four ordinal groups. Order
# matters: it is used for confusion matrices, per-class recall, etc.
# --------------------------------------------------------------------------
GROUP_NAMES = ["underweight", "ideal", "overweight", "obese"]
GROUP_TO_INDEX = {name: i for i, name in enumerate(GROUP_NAMES)}

# BCS score (1-9) -> group name
_BCS_TO_GROUP = {
    1: "underweight", 2: "underweight", 3: "underweight",
    4: "ideal", 5: "ideal",
    6: "overweight", 7: "overweight",
    8: "obese", 9: "obese",
}


def bcs_to_group(score) -> str:
    """Map a 1-9 BCS score to one of the four ordinal groups."""
    return _BCS_TO_GROUP[int(round(float(score)))]


def bcs_to_group_index(score) -> int:
    """Map a 1-9 BCS score to a group index (0..3)."""
    return GROUP_TO_INDEX[bcs_to_group(score)]


# --------------------------------------------------------------------------
# Source-directory -> human-readable source name.
#
# The dataset stores provenance as an internal `source_dir`. This maps those
# to the friendly names used in the dataset card.
# --------------------------------------------------------------------------
SOURCE_MAP = {
    "datasets/hf_aio_cats": "HF AIOmarRehan/Cats_and_Dogs",
    "datasets/raw": "COCO 2017",
    "datasets/hf_catdog": "HF microsoft/cats_vs_dogs",
    "datasets/oxford_normal": "Oxford-IIIT Pet (normal)",
    "datasets/final": "datasets/final (essay)",
    "datasets/hf_munchkin": "HF munchkin",
    "datasets/hf_yashikota_cats": "HF yashikota/cat-image-dataset",
    "datasets/oxford_unusual": "Oxford-IIIT Pet (unusual)",
}


def clean_source(source_dir: str) -> str:
    """Return a friendly source name for a raw `source_dir` value."""
    return SOURCE_MAP.get(source_dir, str(source_dir))


def resolve_image_path(path) -> Path:
    """Resolve a possibly project-relative image path to something on disk.

    Metadata stores paths relative to the project root for portability. Try the
    path as-is first, then relative to PROJECT_ROOT.
    """
    p = Path(path)
    if p.exists():
        return p
    candidate = PROJECT_ROOT / p
    return candidate if candidate.exists() else p


def image_exists(path) -> bool:
    return resolve_image_path(path).exists()


# --------------------------------------------------------------------------
# Misc helpers
# --------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Seed python / numpy (and torch if present) for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def get_logger(name: str = "feline_bcs") -> logging.Logger:
    """A minimal, single-handler logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
