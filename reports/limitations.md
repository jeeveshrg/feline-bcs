# Limitations & Responsible Use

> **This is a research/triage estimate trained on weak model-generated labels.
> It is not veterinary advice, diagnosis, or a substitute for professional
> evaluation.**

FelineBCS is a computer-vision *research* project. Read this before drawing any
conclusion from its output.

## 1. The labels are weak (model-generated)

Every BCS label was produced by **Gemini 3.1 Pro**, not by a veterinarian.
Consequences:

- The model's best case is *agreeing with another AI model*, not being
  clinically correct. Systematic errors of the label model are inherited.
- There is no clinician-verified ground truth anywhere in the pipeline —
  including in the numbers reported in this repo. Reported metrics measure
  agreement with weak labels on a held-out split.

## 2. Severe class imbalance

64% of labels are BCS 5 and ~69% fall in the "ideal" group; "underweight" is
~3% and the scale extremes (1, 2, 9) are each under 1%. The model sees very few
examples of the conditions that matter most clinically (emaciation, obesity),
so it is **least reliable exactly where a wrong answer is most consequential**.
This is why we report per-class recall and balanced accuracy rather than raw
accuracy, and why the demo can *decline* to score.

## 3. Distribution shift

Training images are internet cat/pet photos (COCO, Oxford-IIIT Pet, HF cat
datasets), not clinical intake photos. Lighting, pose, breed mix, coat length,
and the prevalence of body conditions all differ from a real veterinary
setting. Long-haired breeds in particular can hide body shape.

## 4. Single-image, single-view

BCS is properly assessed with **palpation** (ribs, waist, abdominal fat) plus
visual inspection from multiple angles. FelineBCS sees one 2-D crop. Posture
(sitting, curled up), camera angle, and fur routinely hide the waist and
abdomen — the label model itself flags this constantly in its reasoning.

## 5. Modeling choices that bound performance

- The baseline is **frozen CLIP embeddings + a linear head**. It captures
  coarse body shape, not fine-grained fat/muscle assessment.
- No detection of whether the image even contains a cat at inference time
  (the demo will confidently score a photo of a dog, a sofa, or a person).
- Predictions are clipped to 1–9 but the regressor can still be confidently
  wrong on out-of-distribution inputs.

## 6. Fairness / representation gaps

Breed id 1 dominates (~62%); rare breeds and long-haired cats are
under-represented. We do **not** claim the model is unbiased across breeds,
coat types, ages, or kittens (kittens should not be scored on the adult BCS
scale at all).

## 7. What the uncertainty signals do and don't mean

- **Label-model confidence** describes how sure *Gemini* was — a proxy for
  image gradeability, not model correctness.
- **Predictive confidence / entropy** and the **reject option** flag inputs
  where the model itself is unsure. They reduce, but do not eliminate,
  confident errors. A "high confidence" output is still not a diagnosis.

## 8. Out-of-scope / do-not-use

Do **not** use FelineBCS to:

- make feeding, medication, or treatment decisions;
- diagnose disease, malnutrition, or obesity;
- replace or delay a veterinary visit;
- score kittens, pregnant/nursing cats, or non-cats.

## 9. Intended use

A **research artifact and triage aid**: exploring weak supervision,
ordinal evaluation, and uncertainty handling on a real, imperfect dataset; and
optionally flagging *"this cat may be worth a closer look by a professional."*
Any real concern about a cat's body condition should go to a veterinarian.
