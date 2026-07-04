# CatBCS web

Public Next.js frontend for **CatBCS**, the deployable interface for the
**FelineBCS** research project.

> CatBCS is a non-diagnostic research and triage aid. It is not veterinary
> advice.

## Develop

```bash
cd web
npm install
cp .env.example .env.local
npm run dev
```

The local site runs at `http://localhost:3000`.

## Inference backend

The model is not run in the browser, in Next.js, or in Vercel. The frontend calls
the configured Hugging Face Space REST API:

```text
NEXT_PUBLIC_GRADIO_SPACE=jeeveshrg/catbcs
```

The Space should expose the `/analyze` Gradio API endpoint from `app.py`.

## Deploy to Vercel

1. Import the GitHub repository in Vercel.
2. Set **Root Directory** to `web`.
3. Add `NEXT_PUBLIC_GRADIO_SPACE`.
4. Deploy.

## Structure

```text
web/
  app/            Next.js App Router page, layout, and global CSS
  components/     UploadCard and ResultCard
  lib/api.ts      Gradio Space REST client
  public/         Lightweight public visual assets
```
