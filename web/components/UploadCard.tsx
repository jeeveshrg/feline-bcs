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
        <div className="uploader">
          {preview ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={preview} alt="Uploaded preview" className="preview" />
          ) : (
            <span className="uploader-hint">
              <strong>Add a cat photo</strong>
              <br />
              Clear, side-on, full-body shot works best.
            </span>
          )}
        </div>
        <div className="uploader-actions">
          <label className="btn ghost">
            Upload photo
            <input type="file" accept="image/*" onChange={onSelect} />
          </label>
          <label className="btn ghost">
            Take photo
            <input type="file" accept="image/*" capture="environment" onChange={onSelect} />
          </label>
        </div>
        <button className="btn" onClick={onEstimate} disabled={!file || loading}>
          {loading ? "Estimating…" : "Estimate BCS"}
        </button>
        {error && <p className="reject warn">{error}</p>}
      </div>

      {result ? (
        <ResultCard result={result} />
      ) : (
        <div className="card placeholder">
          <p><strong>Your prediction will appear here.</strong></p>
        </div>
      )}
    </div>
  );
}
