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
# edit NEXT_PUBLIC_GRADIO_SPACE
npm run dev
```

The local site runs at `http://localhost:3000`.

## Inference backend

The model is not run in the browser, in Next.js, or in Vercel. The frontend uses
`@gradio/client` to call the configured Hugging Face Space:

```text
NEXT_PUBLIC_GRADIO_SPACE=YOUR_USERNAME/catbcs
```

The Space should expose the `/analyze` Gradio API endpoint from `app.py`.

## Deploy to Vercel

1. Import the GitHub repository in Vercel.
2. Set **Root Directory** to `web`.
3. Add `NEXT_PUBLIC_GRADIO_SPACE`.
4. Deploy.
5. Add the custom domain `catbcs.app` when DNS is ready.

## Structure

```text
web/
  app/            Next.js App Router page, layout, and global CSS
  components/     UploadCard and ResultCard
  lib/api.ts      Gradio Space client
  public/         Lightweight public visual assets
```
