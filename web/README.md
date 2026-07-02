# CatBCS — web

Marketing + demo site for **CatBCS** (public name for the **FelineBCS** research
project). Next.js (App Router), intended for **Vercel**.

> ⚠️ CatBCS is a non-diagnostic research/triage aid — not veterinary advice.

## Develop

```bash
cd web
npm install
npm run dev      # http://localhost:3000
npm run build    # production build (what Vercel runs)
```

## Inference backend

The model is **not** run in the browser or in Vercel. The frontend calls a
separate inference API:

- Set `NEXT_PUBLIC_INFERENCE_API_URL` to a backend that accepts
  `POST {url}/predict` with multipart `image` and returns
  `{ bcs, group, confidence, reject }`.
- If unset, the UI runs in **demo mode** and shows a clearly-labelled placeholder
  result so the site is fully browsable without a backend.

See `lib/api.ts` — swapping in a real backend requires no UI changes.

## Deploy to Vercel

1. Import the repo in Vercel and set the **Root Directory** to `web/`.
2. (Optional) add the `NEXT_PUBLIC_INFERENCE_API_URL` environment variable.
3. Deploy.

## Domains

- primary: **catbcs.app**
- backup: **catbcs.ai**
- backup: **felinebcs.com**

## Structure

```
web/
  app/            layout, page (hero, try, uncertainty, limitations, disclaimer, footer), globals.css
  components/     UploadCard (client) + ResultCard
  lib/api.ts      predictBCS() — backend call or demo fallback
```
