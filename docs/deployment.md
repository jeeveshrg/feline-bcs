# FelineBCS Deployment

FelineBCS deploys as two separate surfaces:

1. **Hugging Face Space**: runs the Gradio model app and handles inference.
2. **Vercel website**: hosts the public CatBCS frontend and calls the Space API.

The Vercel app must not download datasets, run training, or load model artifacts.

## Hugging Face Space

1. Create a new Hugging Face Space named `catbcs`.
2. Choose **Gradio** as the SDK.
3. Copy the contents of `deploy/huggingface-space/` into the root of the Space:

   ```text
   app.py
   felinebcs_predict.py
   requirements.txt
   README.md
   ```

4. Provide the trained model heads separately. The default expected layout in the
   Space runtime is:

   ```text
   models/
     clip_vitb32_regressor.joblib
     clip_vitb32_clf9.joblib
     clip_vitb32_clf4.joblib
   ```

5. If artifacts are stored in a different runtime path, set the Space variable:

   ```text
   FELINEBCS_MODEL_DIR=/path/to/models
   ```

6. Push the Space files. The app exposes the Gradio API endpoint `/analyze`.

If artifacts are missing, the Space starts and shows a clear unavailable-model
message when inference is requested.

Current Space:

```text
https://huggingface.co/spaces/jeeveshrg/catbcs
NEXT_PUBLIC_GRADIO_SPACE=jeeveshrg/catbcs
```

## Vercel Website

1. Import the GitHub repository in Vercel.
2. Set **Root Directory** to `web`.
3. Use the default build command:

   ```text
   npm run build
   ```

4. Add the environment variable:

   ```text
   NEXT_PUBLIC_GRADIO_SPACE=YOUR_USERNAME/catbcs
   ```

5. Deploy.
6. After DNS is ready, add the custom domain:

   ```text
   catbcs.app
   ```

The Vercel frontend uses `@gradio/client` and does not run FelineBCS inference
locally.

Current Vercel deployment:

```text
https://catbcs.vercel.app
```

`catbcs.app` is attached to the Vercel project, but DNS must point to Vercel
before it resolves publicly.

## Local Website Check

```bash
cd web
npm install
cp .env.example .env.local
# edit NEXT_PUBLIC_GRADIO_SPACE
npm run dev
```

## Warnings

- Large artifacts are not committed to this GitHub repository, including
  `models.tar.gz`, `felinebcs_master.parquet`, `.npz` caches, and model files
  such as `.pkl`, `.joblib`, `.pt`, and `.pth`.
- The model labels are weak and model-generated, not veterinary ground truth.
- CatBCS / FelineBCS is not veterinary advice, diagnosis, or a substitute for a
  licensed veterinarian's hands-on examination.
