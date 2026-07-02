# Data

This directory holds the dataset. Nothing here is committed to git except this
README and the small, reproducible `processed_metadata.csv` — the raw dataset
and downloaded images are ignored (see `.gitignore`).

## Source

FelineBCS uses the Hugging Face dataset
[`vhboyr/cat_bcs_10k`](https://huggingface.co/datasets/vhboyr/cat_bcs_10k):
10,000 YOLO-cropped cat images with **model-generated** Body Condition Score
(BCS) annotations produced by Gemini 3.1 Pro. These labels are *weak*: they are
not clinician-verified ground truth. See the model card and limitations report.

## Download

```python
from src.data import download_dataset
download_dataset()                       # full snapshot (images + metadata)
download_dataset(metadata_only=True)     # metadata only (enough for the audit)
```

This calls `huggingface_hub.snapshot_download` and populates
`data/cat_bcs_10k/`.

## Layout after download

```
data/
  cat_bcs_10k/
    images/            # {md5}.jpg crops
    dataset.csv        # id, path, md5                    (image index)
    bcs_scores.csv     # id, bcs_primary, confidence, ... (Gemini weak labels)
    cat_db.json        # id, md5, source_dir, crop meta   (provenance)
    rejected_md5.txt   # md5s rejected during dataset filtering
    train.csv          # separate curated split (see note)
    eval.csv           # separate curated split (see note)
  processed_metadata.csv   # cleaned, joined metadata produced by the audit
```

## Canonical tables vs. the extra splits

The FelineBCS pipeline treats **`dataset.csv` + `bcs_scores.csv` + `cat_db.json`**
(all keyed by `id` 1..10000) as the single source of truth. They join cleanly
and every labeled row has a downloadable image.

`train.csv` / `eval.csv` are a **separate, larger curation** shipped with the
dataset: they live in a different id-space, include dog images, and reference
images that are *not* part of the 10k crop folder. The audit reports on them
for transparency, but V1 builds its own stratified splits from the 10k scored
cat images so that image availability is guaranteed.

## Processed metadata schema

`processed_metadata.csv` (produced by `notebooks/01_dataset_audit.ipynb` or
`src.data.build_processed_metadata`):

| column        | description                                          |
|---------------|------------------------------------------------------|
| `id`          | dataset id (1..10000)                                |
| `md5`         | image md5 (also the image filename stem)             |
| `image_path`  | resolved path to the image                           |
| `bcs_score`   | Gemini weak label, 1–9                               |
| `bcs_group`   | grouped label: underweight / ideal / overweight / obese |
| `confidence`  | label-model self-reported confidence, 1–9            |
| `breed_id`    | Gemini breed id (1–20)                               |
| `source`      | friendly source-dataset name                         |
