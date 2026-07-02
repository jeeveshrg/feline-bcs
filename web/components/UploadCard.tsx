"use client";

import { useState } from "react";
import { predictBCS, type Prediction } from "@/lib/api";
import { ResultCard } from "./ResultCard";

export function UploadCard() {
  const [preview, setPreview] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function onSelect(e: React.ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0] ?? null;
    setResult(null);
    setError(null);
    setFile(f);
    setPreview(f ? URL.createObjectURL(f) : null);
  }

  async function onEstimate() {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      setResult(await predictBCS(file));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="upload-grid">
      <div className="card">
        <label className="uploader">
          <input type="file" accept="image/*" onChange={onSelect} />
          {preview ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={preview} alt="Uploaded preview" className="preview" />
          ) : (
            <span className="uploader-hint">
              <strong>Upload a cat photo</strong>
              <br />
              Click to choose an image — a clear, side-on, full-body shot works best.
            </span>
          )}
        </label>
        <button className="btn" onClick={onEstimate} disabled={!file || loading}>
          {loading ? "Estimating…" : "Estimate BCS"}
        </button>
        {error && <p className="reject warn">{error}</p>}
      </div>

      {result ? (
        <ResultCard result={result} />
      ) : (
        <div className="card placeholder">
          <p>Your prediction will appear here.</p>
          <p className="muted">
            CatBCS estimates a 9-point body-condition score with an
            uncertainty-based reject option. It is a research/triage aid — see the
            disclaimer below.
          </p>
        </div>
      )}
    </div>
  );
}
