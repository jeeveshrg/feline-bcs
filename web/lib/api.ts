import { Client, handle_file, type client_return } from "@gradio/client";

const GRADIO_SPACE = process.env.NEXT_PUBLIC_GRADIO_SPACE?.trim();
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

export const GROUP_LABEL: Record<BcsGroup, string> = {
  underweight: "Underweight (BCS 1-3)",
  ideal: "Ideal (BCS 4-5)",
  overweight: "Overweight (BCS 6-7)",
  obese: "Obese (BCS 8-9)",
};

let clientPromise: Promise<client_return> | null = null;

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

function getClient() {
  if (!GRADIO_SPACE) {
    throw new Error(
      "Missing NEXT_PUBLIC_GRADIO_SPACE. Set it to YOUR_USERNAME/catbcs before using live inference.",
    );
  }
  clientPromise ??= Client.connect(GRADIO_SPACE);
  return clientPromise;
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

export async function predictBCS(file: File): Promise<Prediction> {
  try {
    const client = await getClient();
    const response = await client.predict<GradioAnalyzeData>("/analyze", {
      img: handle_file(file),
    });
    const apiPayload = Array.isArray(response.data) ? response.data[3] : undefined;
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
