const DEFAULT_GRADIO_SPACE = "jeeveshrg/catbcs";
const configuredSpace = process.env.NEXT_PUBLIC_GRADIO_SPACE?.trim();
const validSpacePattern = /^[a-z0-9][a-z0-9-]*\/[a-z0-9][a-z0-9-]*$/i;
const GRADIO_SPACE =
  configuredSpace && validSpacePattern.test(configuredSpace) ? configuredSpace : DEFAULT_GRADIO_SPACE;
const GRADIO_SPACE_URL = process.env.NEXT_PUBLIC_GRADIO_SPACE_URL?.trim();
const REJECT_THRESHOLD = 1.5;

export type BcsGroup = "underweight" | "ideal" | "overweight" | "obese";

export interface Prediction {
  bcs: number;
  bcsRounded: number;
  group: BcsGroup;
  groupLabel: string;
  reject: boolean;
  disagreement: number;
  ttaStd: number;
  classifierExpected: number;
  groupClassifier: string;
  groupAgree: boolean;
  prob9: Record<string, number>;
  agreementScore: number;
}

interface GradioPrediction {
  bcs?: number;
  bcs_rounded?: number;
  group?: string;
  group_classifier?: string;
  group_agree?: boolean;
  classifier_expected?: number;
  tta_std?: number;
  disagreement?: number;
  reject?: boolean;
  prob9?: Record<string, number>;
  error?: string;
}

type GradioAnalyzeData = [string, unknown, string, GradioPrediction];
type GradioFileRef = Record<string, unknown>;

export const GROUP_LABEL: Record<BcsGroup, string> = {
  underweight: "Underweight (BCS 1-3)",
  ideal: "Ideal (BCS 4-5)",
  overweight: "Overweight (BCS 6-7)",
  obese: "Obese (BCS 8-9)",
};

export function bcsToGroup(bcs: number): BcsGroup {
  const b = Math.round(bcs);
  if (b <= 3) return "underweight";
  if (b <= 5) return "ideal";
  if (b <= 7) return "overweight";
  return "obese";
}

function groupFromLabel(label: string | undefined, bcs: number): BcsGroup {
  const normalized = label?.toLowerCase() ?? "";
  if (normalized.includes("underweight")) return "underweight";
  if (normalized.includes("ideal")) return "ideal";
  if (normalized.includes("overweight")) return "overweight";
  if (normalized.includes("obese")) return "obese";
  return bcsToGroup(bcs);
}

function spaceRootUrl(): string {
  if (GRADIO_SPACE_URL) return GRADIO_SPACE_URL.replace(/\/$/, "");
  return `https://${GRADIO_SPACE.replace("/", "-")}.hf.space`;
}

function normalizePrediction(data: GradioPrediction): Prediction {
  if (data.error) {
    throw new Error(`The Hugging Face Space is running, but inference is unavailable: ${data.error}`);
  }
  if (typeof data.bcs !== "number") {
    throw new Error("The Hugging Face Space returned an unexpected prediction payload.");
  }

  const group = groupFromLabel(data.group, data.bcs);
  const disagreement = Number(data.disagreement ?? 0);
  const agreementScore = Math.max(0, Math.min(1, 1 - disagreement / REJECT_THRESHOLD));

  return {
    bcs: data.bcs,
    bcsRounded: Number(data.bcs_rounded ?? Math.round(data.bcs)),
    group,
    groupLabel: data.group ?? GROUP_LABEL[group],
    reject: Boolean(data.reject),
    disagreement,
    ttaStd: Number(data.tta_std ?? 0),
    classifierExpected: Number(data.classifier_expected ?? data.bcs),
    groupClassifier: data.group_classifier ?? "Unavailable",
    groupAgree: Boolean(data.group_agree),
    prob9: data.prob9 ?? {},
    agreementScore,
  };
}

function extractUploadedPath(payload: unknown): string {
  if (Array.isArray(payload) && payload.length > 0) {
    const first = payload[0];
    if (typeof first === "string") return first;
    if (Array.isArray(first) && typeof first[0] === "string") return first[0];
    if (typeof first === "object" && first && "path" in first) {
      return String((first as { path: string }).path);
    }
  }
  throw new Error("The Hugging Face Space returned an invalid upload response.");
}

async function uploadToSpace(file: File): Promise<GradioFileRef> {
  const form = new FormData();
  form.append("files", file, file.name || "cat-photo.png");

  const response = await fetch(`${spaceRootUrl()}/gradio_api/upload`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    throw new Error(`The Hugging Face Space upload failed (${response.status}).`);
  }

  const payload = (await response.json()) as unknown;
  return { path: extractUploadedPath(payload), meta: { _type: "gradio.FileData" } };
}

function parseSsePayload(raw: string): unknown {
  const lines = raw.split("\n");
  let lastData: string | null = null;
  let sawError = false;

  for (const line of lines) {
    if (line.startsWith("event: error")) {
      sawError = true;
    }
    if (line.startsWith("data: ")) {
      lastData = line.slice(6);
    }
  }

  if (sawError) {
    throw new Error("The Hugging Face Space returned an inference error.");
  }
  if (!lastData || lastData === "[DONE]") {
    throw new Error("The Hugging Face Space returned an empty prediction.");
  }
  return JSON.parse(lastData);
}

async function callAnalyze(fileRef: GradioFileRef): Promise<GradioAnalyzeData> {
  const root = spaceRootUrl();
  const start = await fetch(`${root}/gradio_api/call/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ data: [fileRef] }),
  });
  if (!start.ok) {
    throw new Error(`The Hugging Face Space inference failed (${start.status}).`);
  }

  const started = (await start.json()) as { event_id?: string };
  if (!started.event_id) {
    throw new Error("The Hugging Face Space did not return an event id.");
  }

  const result = await fetch(`${root}/gradio_api/call/analyze/${started.event_id}`);
  if (!result.ok) {
    throw new Error(`The Hugging Face Space prediction fetch failed (${result.status}).`);
  }

  const payload = parseSsePayload(await result.text());
  if (!Array.isArray(payload)) {
    throw new Error("The Hugging Face Space returned an unexpected prediction payload.");
  }
  return payload as GradioAnalyzeData;
}

export async function predictBCS(file: File): Promise<Prediction> {
  try {
    const uploaded = await uploadToSpace(file);
    const responseData = await callAnalyze(uploaded);
    const apiPayload = responseData[3];
    if (!apiPayload || typeof apiPayload !== "object") {
      throw new Error("The Hugging Face Space did not return the expected API payload.");
    }
    return normalizePrediction(apiPayload);
  } catch (error) {
    if (error instanceof Error) {
      throw error;
    }
    throw new Error("Prediction failed while contacting the Hugging Face Space.");
  }
}
