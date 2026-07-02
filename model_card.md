# Model Card — FelineBCS (CLIP ViT-B/32 regressor)

## Model summary
FelineBCS estimates a 9-point **Body Condition Score** from a single RGB photo of a cat
or dog. Production model = a frozen **OpenAI CLIP ViT-B/32** visual encoder (512-d) with
a trained **MLP regression head** (`hidden_layer_sizes=(256,)`) on top. Two auxiliary
classifier heads (9-way and 4-way grouped) provide a probability distribution and a
disagreement-based confidence signal.

- **Task:** ordinal regression, BCS ∈ {1,…,9}.
- **Input:** one RGB image. Best case: clear, side-on, full-body, single animal.
- **Output:** continuous BCS (1–9), rounded BCS, weight group
  {Underweight 1–3 / Ideal 4–5 / Overweight 6–7 / Obese 8–9}, 9-way probability
  distribution, regressor–classifier disagreement, and a **reject flag**.
- **License / base models:** repository code is MIT; model and derived artifacts inherit constraints from the source dataset and are provided for research use only. Base components include CLIP (OpenAI), timm backbones (evaluated), and scikit-learn heads.

## ⚠️ Intended use & non-diagnostic disclaimer
FelineBCS is a **research and triage aid**. It was trained on **weak labels produced by a
vision-language model (Google Gemini)**, not on veterinary assessments. It has **never
been validated against hands-on BCS by a veterinarian**, and palpation (fat cover over
ribs, waist, abdominal tuck) — which no photo captures — is part of a real BCS.

**Do not** use FelineBCS to make feeding, dieting, medication, or health decisions for a
real animal. Body-condition and weight management for a specific pet must be decided by a
**licensed veterinarian** with a physical exam and the full clinical picture. Any personal
health/veterinary decision requires a qualified professional; this tool does not provide,
and is not a substitute for, that judgement.

## Training data
- **Source:** Hugging Face `vhboyr/cat_bcs_10k`; 16,690 unique labeled images (by md5),
  100% obtained.
- **Labels:** BCS 1–9 assigned by Google Gemini + confidence + free-text reasoning.
  **Weak, single-annotator, model-generated. No ground truth.**
- **Splits (leakage-free, by md5):** train 14,442 / val 1,970 / held-out test 278.
- Features cached from frozen backbones; **no backbone fine-tuning**.

## Evaluation
Held-out test = 278 images (139 cat + 139 dog), 0 md5 overlap with train/val.

| Metric | Production (CLIP reg) |
|---|---|
| MAE (continuous) | 0.83 |
| within-1 (rounded) | 0.82 |
| QWK (rounded) | 0.879 |
| MAE — dogs | 0.72 |
| MAE — cats | 0.94 |

Regressor heads beat classifier heads on all three backbones; 9-way softmax classifiers
are badly over-confident (ECE 0.31–0.35). Reject option (regressor–classifier
disagreement > 1.5): at ~70% coverage MAE improves 0.83 → 0.74.

## Known biases & limitations
1. **Labels are weak (Gemini), not veterinary.** Any systematic error the labeler makes
   (e.g. defaulting to BCS 5) is inherited by the model. **54% of training labels are
   BCS = 5.**
2. **Regression to the mean at the tails.** Because of the label imbalance the regressor
   pulls extreme scores toward 5; genuine BCS 1–2 and 8–9 animals are under-predicted in
   magnitude.
3. **Species mixture.** Trained on cats *and* 3,701 dogs; behaves species-agnostically
   and is actually more accurate on dogs. Not specialised to any breed.
4. **Photo-only.** Cannot palpate. A fluffy or long-haired animal that looks round may be
   ideal underneath, and vice-versa — a limitation no image model can overcome.
5. **No calibrated probability.** The 9-way distribution is over-confident; use the
   reject flag, not the raw softmax, as the confidence signal.
6. **Domain.** Trained on this dataset's photo distribution; out-of-domain images
   (clinical/thermal/overhead, non-pet animals, drawings) are unsupported.

## Failure-case catalogue
Where FelineBCS is expected to be unreliable — the reject flag catches some, not all:

| Failure mode | Why | Mitigation |
|---|---|---|
| **Fluffy / long-haired coats** | Coat volume masks true body outline; model reads silhouette as heavier. | Prefer wet/short-coat or side-on shots; reject flag sometimes fires. |
| **Occlusion / partial subject** | Head-only, cropped, or blanket-covered body removes the torso cues BCS depends on. | Require full-body framing. |
| **Extreme BCS (1–2, 8–9)** | Rare in weak labels; regressor compresses toward the mean. | Treat tail predictions as "at least this extreme," not exact. |
| **Non-cat/dog or multi-animal frames** | cat+dog pairs and other species exist in source; model has no subject-selection. | One animal per frame. |
| **Synthetic / 3D-rendered images** | Present in the source data; unnatural texture and proportion. | Out of scope; flag manually. |
| **Unusual pose (curled, overhead, back-on)** | Training favours side-on; body shape ambiguous otherwise. | Side-on, standing. |
| **Heavy over-confidence of 9-way head** | Softmax is miscalibrated (ECE ~0.31). | Use regressor + reject flag, not raw class probability. |

Two of the five demo images in `app_demo.png` (the BCS-1 and BCS-3 examples) are
synthetic 3D renders — a live reminder that source contamination reaches the test split.

## Provenance
- Environment: `felinebcs` conda env (Python 3.11; torch CPU, torchvision, timm,
  open_clip_torch, scikit-learn, pandas). CPU-only, 16 GB, no GPU.
- Full pipeline, audit, and reject-option analysis reproducible from the scripts and
  artifacts listed in `README.md`.
- Do not relicense the source dataset or derived labels as original project data. Any public artifact host should include license metadata, source provenance, and responsible-use documentation.
