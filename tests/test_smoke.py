"""Lightweight CI smoke tests.

These deliberately avoid the heavy path: no torch/CLIP, no Hugging Face
download, and no trained model/embedding artifacts. Where a model is needed we
build a tiny synthetic bundle on random vectors and stub out the CLIP embedder,
so the whole suite runs in seconds on a clean machine.
"""
import glob
import importlib
import re
from pathlib import Path

import joblib
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
EMBED_DIM = 512

DISCLAIMER_KEY = "not veterinary advice"


# --------------------------------------------------------------------------
# 1. Import smoke — every src module imports without side effects
# --------------------------------------------------------------------------
SRC_MODULES = [
    "src",
    "src.utils",
    "src.data",
    "src.preprocessing",
    "src.uncertainty",
    "src.train",
    "src.evaluate",
    "src.predict",
]


@pytest.mark.parametrize("modname", SRC_MODULES)
def test_import_src_module(modname):
    mod = importlib.import_module(modname)
    assert mod is not None


def test_grouping_and_disclaimer_constants():
    from src.utils import DISCLAIMER, GROUP_NAMES, bcs_to_group

    assert GROUP_NAMES == ["underweight", "ideal", "overweight", "obese"]
    assert bcs_to_group(1) == "underweight"
    assert bcs_to_group(5) == "ideal"
    assert bcs_to_group(7) == "overweight"
    assert bcs_to_group(9) == "obese"
    assert DISCLAIMER_KEY in DISCLAIMER.lower()


# --------------------------------------------------------------------------
# 2. Uncertainty math smoke (pure numpy, no model)
# --------------------------------------------------------------------------
def test_uncertainty_helpers():
    from src.uncertainty import (
        confidence_from_probs,
        predictive_entropy,
        rejection_curve,
        should_reject,
    )

    probs = np.array([[0.97, 0.01, 0.01, 0.01], [0.25, 0.25, 0.25, 0.25]])
    conf = confidence_from_probs(probs)
    ent = predictive_entropy(probs, normalize=True)
    assert conf[0] > conf[1]                 # peaked row is more confident
    assert ent[1] == pytest.approx(1.0, abs=1e-6)   # uniform -> max entropy
    assert should_reject(probs)[1] and not should_reject(probs)[0]

    rc = rejection_curve(np.array([0.1, 0.2, 0.9, 0.95]), np.array([0, 0, 1, 1]))
    assert rc["coverage"][-1] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# 3. Prediction-class smoke — synthetic bundle + stubbed embedder
# --------------------------------------------------------------------------
@pytest.fixture
def synthetic_bundle(tmp_path):
    """A tiny, real (sklearn) model bundle fit on random features."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    from src.utils import GROUP_NAMES

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, EMBED_DIM)).astype(np.float32)
    y_score = rng.integers(1, 10, size=80).astype(float)
    y_group = rng.integers(0, 4, size=80)
    # guarantee all four classes are present
    y_group[:4] = [0, 1, 2, 3]

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    reg = Ridge(alpha=1.0).fit(Xs, y_score)
    clf = LogisticRegression(max_iter=500).fit(Xs, y_group)

    bundle = {
        "scaler": scaler,
        "regressor": reg,
        "classifier": clf,
        "group_names": GROUP_NAMES,
        "clip_model": "stub",
        "class_order": list(clf.classes_),
    }
    path = tmp_path / "bundle.joblib"
    joblib.dump(bundle, path)
    return path


def test_predictor_smoke(synthetic_bundle, monkeypatch):
    import src.predict as predict_mod
    from src.utils import GROUP_NAMES

    # stub the CLIP embedder so no torch/transformers/download is needed
    monkeypatch.setattr(
        predict_mod, "embed_single",
        lambda *a, **k: np.random.default_rng(1).normal(size=EMBED_DIM).astype(np.float32),
    )

    predictor = predict_mod.BCSPredictor(synthetic_bundle)
    result = predictor.predict(Image.new("RGB", (64, 64), (128, 128, 128)))

    for key in ["bcs_score", "bcs_group", "group_probabilities",
                "confidence", "uncertainty_entropy", "low_confidence", "disclaimer"]:
        assert key in result
    assert 1.0 <= result["bcs_score"] <= 9.0
    assert result["bcs_group"] in GROUP_NAMES
    assert set(result["group_probabilities"]) == set(GROUP_NAMES)
    assert sum(result["group_probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert DISCLAIMER_KEY in result["disclaimer"].lower()


# --------------------------------------------------------------------------
# 4. App import smoke — the Streamlit demo module imports cleanly
# --------------------------------------------------------------------------
def test_app_imports():
    # NOTE: the demo is built with Streamlit (not Gradio); we smoke-test the
    # real app module. Importing outside a Streamlit run only logs a benign
    # "missing ScriptRunContext" warning.
    app = importlib.import_module("app.streamlit_app")
    assert hasattr(app, "main")
    assert DISCLAIMER_KEY in app.DISCLAIMER.lower()


# --------------------------------------------------------------------------
# 5. Notebook smoke — valid JSON + code cells parse (no execution/download)
# --------------------------------------------------------------------------
def _strip_magics(source: str) -> str:
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            continue
        lines.append(line)
    return "\n".join(lines)


@pytest.mark.parametrize("nb_path", sorted(glob.glob(str(ROOT / "notebooks" / "*.ipynb"))))
def test_notebook_valid_and_parses(nb_path):
    import nbformat

    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            compile(_strip_magics(cell.source), f"{Path(nb_path).name}[{i}]", "exec")


# --------------------------------------------------------------------------
# 6. Disclaimer presence across the required surfaces
# --------------------------------------------------------------------------
@pytest.mark.parametrize("rel", [
    "README.md",
    "reports/model_card.md",
    "reports/limitations.md",
])
def test_disclaimer_present_in_docs(rel):
    raw = (ROOT / rel).read_text(encoding="utf-8").lower()
    # collapse markdown blockquotes / line wraps so wrapped text still matches
    text = re.sub(r"\s+", " ", raw.replace(">", " "))
    assert DISCLAIMER_KEY in text
    # the substantive caveat, not just the phrase
    assert re.search(r"not veterinary advice.*substitute for professional", text)


def test_disclaimer_present_in_app():
    # The app imports the canonical DISCLAIMER (checked in test_app_imports) and
    # surfaces the "not veterinary advice" banner in its own source.
    src = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8").lower()
    assert DISCLAIMER_KEY in src
    assert "disclaimer" in src
