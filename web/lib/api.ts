// Inference client for CatBCS.
//
// The heavy model (CLIP backbone + trained heads) is NOT run in the browser or
// in Vercel. When `NEXT_PUBLIC_INFERENCE_API_URL` is set, we POST the image to
// that backend; otherwise we return a clearly-labelled demo result so the UI is
// fully browsable without any model. Swapping in a real backend later requires
// no UI changes.

export type BcsGroup = "underweight" | "ideal" | "overweight" | "obese";

export interface Prediction {
  bcs: number; // 1..9 (one decimal)
  group: BcsGroup;
  groupLabel: string;
  confidence: number; // 0..1
  reject: boolean; // true = low-confidence, treat as unreliable
  isDemo: boolean; // true = mock result, no real model ran
}

export const GROUP_LABEL: Record<BcsGroup, string> = {
  underweight: "Underweight (BCS 1–3)",
  ideal: "Ideal (BCS 4–5)",
  overweight: "Overweight (BCS 6–7)",
  obese: "Obese (BCS 8–9)",
};

export function bcsToGroup(bcs: number): BcsGroup {
  const b = Math.round(bcs);
  if (b <= 3) return "underweight";
  if (b <= 5) return "ideal";
  if (b <= 7) return "overweight";
  return "obese";
}

const INFERENCE_API_URL = process.env.NEXT_PUBLIC_INFERENCE_API_URL;

/** Predict a body-condition score for an image. */
export async function predictBCS(file: File): Promise<Prediction> {
  if (INFERENCE_API_URL) {
    const form = new FormData();
    form.append("image", file);
    const res = await fetch(`${INFERENCE_API_URL.replace(/\/$/, "")}/predict`, {
      method: "POST",
      body: form,
    });
    if (!res.ok) {
      throw new Error(`Inference API error: ${res.status}`);
    }
    const data = await res.json();
    const group: BcsGroup = data.group ?? bcsToGroup(data.bcs);
    return {
      bcs: data.bcs,
      group,
      groupLabel: GROUP_LABEL[group],
      confidence: data.confidence ?? 0,
      reject: Boolean(data.reject),
      isDemo: false,
    };
  }

  // --- Demo fallback (no backend configured) ---
  await new Promise((r) => setTimeout(r, 500));
  const bcs = 4 + (file.size % 4); // pseudo-varying 4..7, deterministic per file
  const group = bcsToGroup(bcs);
  return {
    bcs,
    group,
    groupLabel: GROUP_LABEL[group],
    confidence: 0.62 + ((file.size % 30) / 100), // 0.62..0.91
    reject: bcs <= 4,
    isDemo: true,
  };
}
