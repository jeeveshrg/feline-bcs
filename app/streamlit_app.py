"""FelineBCS — responsible-use Streamlit demo.

Upload a cat photo, get a weak-label BCS estimate, a grouped category, and an
uncertainty read-out. The responsible-use disclaimer is shown on every screen
and attached to every prediction.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

# Make `src` importable when run via `streamlit run app/streamlit_app.py`
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import DISCLAIMER, GROUP_NAMES  # noqa: E402
from src.train import MODEL_BUNDLE_PATH  # noqa: E402

GROUP_HELP = {
    "underweight": "BCS 1–3 — too thin",
    "ideal": "BCS 4–5 — healthy range",
    "overweight": "BCS 6–7 — above ideal",
    "obese": "BCS 8–9 — well above ideal",
}

st.set_page_config(page_title="FelineBCS", page_icon="🐈", layout="centered")


@st.cache_resource(show_spinner="Loading model…")
def get_predictor(bundle_path: str):
    from src.predict import BCSPredictor

    return BCSPredictor(bundle_path)


def disclaimer_banner():
    st.warning(f"⚠️ **Not veterinary advice.** {DISCLAIMER}")


def main():
    st.title("🐈 FelineBCS")
    st.caption(
        "Weakly supervised, uncertainty-aware body-condition scoring for cats — "
        "a research/triage aid."
    )
    disclaimer_banner()

    with st.sidebar:
        st.header("About")
        st.markdown(
            "- Labels are **AI-generated** (Gemini), not vet-verified.\n"
            "- Backbone: frozen **CLIP** + linear heads.\n"
            "- The model may **decline to score** low-confidence images."
        )
        st.divider()
        conf_threshold = st.slider("Confidence threshold", 0.30, 0.90, 0.55, 0.05)
        entropy_threshold = st.slider("Entropy threshold", 0.50, 1.00, 0.85, 0.05)
        st.divider()
        st.markdown(
            "[Model card](../reports/model_card.md) · "
            "[Limitations](../reports/limitations.md)"
        )

    bundle_exists = Path(MODEL_BUNDLE_PATH).exists()
    if not bundle_exists:
        st.info(
            "No trained model found. Train one with:\n\n"
            "```bash\npython -m src.train\n```\n\n"
            "The uploader below is enabled once a model bundle exists."
        )

    uploaded = st.file_uploader(
        "Upload a cat photo", type=["jpg", "jpeg", "png"], disabled=not bundle_exists
    )

    if uploaded is not None and bundle_exists:
        from PIL import Image

        image = Image.open(uploaded).convert("RGB")
        col_img, col_res = st.columns([1, 1])
        with col_img:
            st.image(image, caption="Uploaded image", use_container_width=True)

        predictor = get_predictor(str(MODEL_BUNDLE_PATH))
        result = predictor.predict(
            image, conf_threshold=conf_threshold, entropy_threshold=entropy_threshold
        )

        with col_res:
            st.metric("Estimated BCS", f"{result['bcs_score']} / 9")
            group = result["bcs_group"]
            st.metric("Category", group.capitalize(), help=GROUP_HELP.get(group, ""))
            st.metric("Model confidence", f"{result['confidence']:.0%}")

        if result["low_confidence"]:
            st.error(
                "🚫 **Low confidence — estimate withheld / treat with caution.** "
                "The image may be hard to grade (pose, cropping, non-cat, or an "
                "under-represented body condition). Consider a clearer, "
                "side-on photo — or better, ask a veterinarian."
            )

        st.subheader("Group probabilities")
        probs = result["group_probabilities"]
        top = result["bcs_group"]
        fig, ax = plt.subplots(figsize=(6, 2.4))
        vals = [probs[g] for g in GROUP_NAMES]
        colors = ["#E45756" if g == top else "#C9D3DE" for g in GROUP_NAMES]
        bars = ax.barh(GROUP_NAMES[::-1], vals[::-1], color=colors[::-1])
        ax.set_xlim(0, 1)
        ax.set_xlabel("probability")
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for g, v in zip(GROUP_NAMES[::-1], vals[::-1]):
            ax.text(v + 0.01, g, f"{v:.0%}", va="center", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)

        st.caption(
            f"Uncertainty (normalized entropy): {result['uncertainty_entropy']:.2f}  ·  "
            f"rounded BCS: {result['bcs_score_rounded']}"
        )

        st.divider()
        st.markdown(f"**Reminder.** {result['disclaimer']}")

    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
