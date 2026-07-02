"""Single-image inference for the demo and CLI.

Wraps a trained bundle into one call that returns the BCS score, the grouped
category, calibrated group probabilities, and the uncertainty signals used by
the reject option — always accompanied by the responsible-use disclaimer.
"""
from __future__ import annotations

import argparse

import numpy as np

from .preprocessing import embed_single, load_image
from .train import MODEL_BUNDLE_PATH, load_bundle
from .uncertainty import confidence_from_probs, predictive_entropy, should_reject
from .utils import DISCLAIMER, GROUP_NAMES, resolve_image_path


class BCSPredictor:
    """Load once, predict many. Used by the Streamlit app and the CLI."""

    def __init__(self, bundle_path=MODEL_BUNDLE_PATH):
        self.bundle = load_bundle(bundle_path)
        self.clip_model = self.bundle["clip_model"]
        self.class_order = self.bundle.get("class_order",
                                           list(self.bundle["classifier"].classes_))

    def _group_probs(self, Xs) -> np.ndarray:
        proba = self.bundle["classifier"].predict_proba(Xs)[0]
        probs = np.zeros(len(GROUP_NAMES))
        for col, cls in enumerate(self.class_order):
            probs[cls] = proba[col]
        return probs

    def predict(self, image, conf_threshold=0.55, entropy_threshold=0.85) -> dict:
        """Predict on a PIL image or path. Returns a JSON-friendly dict."""
        img = image if hasattr(image, "convert") else load_image(resolve_image_path(image))
        emb = embed_single(img, model_name=self.clip_model).reshape(1, -1)
        Xs = self.bundle["scaler"].transform(emb)

        raw_score = float(self.bundle["regressor"].predict(Xs)[0])
        bcs_score = float(np.clip(raw_score, 1.0, 9.0))
        probs = self._group_probs(Xs)

        group_idx = int(np.argmax(probs))
        confidence = float(confidence_from_probs(probs.reshape(1, -1))[0])
        entropy = float(predictive_entropy(probs.reshape(1, -1), normalize=True)[0])
        reject = bool(should_reject(probs.reshape(1, -1), conf_threshold, entropy_threshold)[0])

        return {
            "bcs_score": round(bcs_score, 1),
            "bcs_score_rounded": int(round(bcs_score)),
            "bcs_group": GROUP_NAMES[group_idx],
            "group_probabilities": {GROUP_NAMES[i]: float(probs[i]) for i in range(len(probs))},
            "confidence": round(confidence, 3),
            "uncertainty_entropy": round(entropy, 3),
            "low_confidence": reject,
            "disclaimer": DISCLAIMER,
        }


def main():
    parser = argparse.ArgumentParser(description="Predict BCS for one image")
    parser.add_argument("image")
    parser.add_argument("--bundle", default=str(MODEL_BUNDLE_PATH))
    args = parser.parse_args()

    predictor = BCSPredictor(args.bundle)
    result = predictor.predict(args.image)

    print(f"\nBCS score : {result['bcs_score']} / 9  ({result['bcs_group']})")
    print(f"confidence: {result['confidence']:.2f}  entropy: {result['uncertainty_entropy']:.2f}")
    if result["low_confidence"]:
        print("  ! low confidence — treat this estimate with extra caution")
    print("group probabilities:")
    for g, p in result["group_probabilities"].items():
        print(f"  {g:<11} {p:.3f}")
    print(f"\n{result['disclaimer']}")


if __name__ == "__main__":
    main()
