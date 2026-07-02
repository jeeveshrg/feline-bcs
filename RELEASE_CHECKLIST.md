# Release Checklist — FelineBCS

Run through this before publishing a release (e.g. tagging `vX.Y.Z` or making
the repository public). Check every box; if one fails, fix it before shipping.

> ⚠️ FelineBCS is **non-diagnostic**. It is trained on weak, model-generated
> (Gemini) labels — not veterinary ground truth — and is a research/triage aid,
> not veterinary advice. This must remain true of every release.

## 1. Local install works
- [ ] Fresh environment installs cleanly:
      `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- [ ] Python version documented and matches what's tested (CI uses 3.11).
- [ ] No import errors: `PYTHONPATH=src python -c "import felinebcs_predict"`.

## 2. Prediction smoke test works
- [ ] Artifacts extracted: `tar xzf models.tar.gz` → `models/clip_vitb32_*.joblib` present.
- [ ] Single-image inference runs and returns a BCS 1–9, weight group,
      classifier distribution, disagreement value, and reject flag:
      `PYTHONPATH=src python src/felinebcs_predict.py path/to/cat.jpg`
- [ ] Output includes the non-diagnostic disclaimer.

## 3. Gradio app launches
- [ ] `PYTHONPATH=src python app/app.py` starts and serves on http://localhost:7860
      (needs `models/` extracted).
- [ ] Uploading a photo returns BCS + group + score distribution + reject warning.
- [ ] The non-veterinary disclaimer is **visible in the UI** (not just the code).

## 4. Figures render in README
- [ ] Every image referenced in `README.md` exists under `figures/` and renders on
      GitHub (audit distributions, model comparison, target balance, uncertainty
      analysis, demo).
- [ ] Figures are small committed PNGs, not multi-MB blobs or placeholders.

## 5. Artifacts are documented but NOT committed
- [ ] `.gitignore` blocks model/data/cache: `*.tar.gz`, `*.zip`, `*.parquet`,
      `*.npz`, `*.pkl`, `*.joblib`, `*.pt/.pth/.onnx/.ckpt`, `data/`,
      `artifacts/models/`, `artifacts/cache/`.
- [ ] `git ls-files` contains **no** large binaries. Quick check:
      `git ls-tree -r -l HEAD | awk '$4 > 500000'` returns nothing.
- [ ] `artifacts/README.md` lists the expected artifacts (`models.tar.gz`,
      `felinebcs_master.parquet`, feature `.npz`) and where to get them.
- [ ] README points to a concrete download location (Release asset / Hugging Face)
      for `models.tar.gz` so a fresh clone can actually run the app.

## 6. Model / data limitations are clear
- [ ] `README.md` carries the non-diagnostic banner near the top.
- [ ] `model_card.md` has: intended use, known biases & limitations, and a
      failure-case catalogue.
- [ ] Weak-label caveat (Gemini labels, no vet ground truth) is stated.
- [ ] Species caveat is stated (dataset mixes cats **and dogs**; BCS 1–9 applied
      to both; model is actually more accurate on dogs).
- [ ] Label-imbalance caveat is stated (BCS 5 ≈ 54% of labels).
- [ ] `LICENSE` present; dataset/artifact provenance and responsible-use context
      noted (do not relicense the dataset or derived labels).

## 7. Repository hygiene / CI
- [ ] CI runs on push/PR (lint + felinebcs_predict/app import smoke, using
      `requirements.txt` only — no full dataset download, no trained models,
      no parquet/`.npz` caches, no training) and is green.
- [ ] No secrets, tokens, or absolute local paths committed.
- [ ] Commit history is clean (no AI/agent attribution) and authored by the
      project owner.
- [ ] `README` badges (CI, license) resolve.

## 8. Tag & release
- [ ] Version bumped / decided (semver).
- [ ] Annotated tag pushed: `git tag -a vX.Y.Z -m "…" && git push origin vX.Y.Z`.
- [ ] GitHub Release created from the tag, with `models.tar.gz` (and any other
      large artifacts) attached as release assets so the app is runnable.
- [ ] Release notes summarise metrics, caveats, and the non-diagnostic disclaimer.

## 9. Website (CatBCS)
- [ ] `web/` builds locally (`cd web && npm install && npm run build`).
- [ ] Deployed to Vercel; hero, upload UI, result card, uncertainty, limitations,
      disclaimer, GitHub + model-card links all present.
- [ ] Domain configured — primary `catbcs.app` (backups `catbcs.ai`, `felinebcs.com`).
- [ ] If inference is wired, `NEXT_PUBLIC_INFERENCE_API_URL` points at a real
      backend; otherwise the UI clearly shows it is a demo placeholder.
