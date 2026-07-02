import type { Prediction } from "@/lib/api";

export function ResultCard({ result }: { result: Prediction }) {
  const pct = Math.round(result.confidence * 100);
  return (
    <div className="card result" aria-live="polite">
      <div className="result-head">
        <div>
          <div className="result-label">Estimated BCS</div>
          <div className="result-score">{result.bcs.toFixed(1)} / 9</div>
        </div>
        <div className="result-group">{result.groupLabel}</div>
      </div>

      <div className="meter" role="img" aria-label={`Confidence ${pct}%`}>
        <div className="meter-fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="result-conf">Model confidence: {pct}%</div>

      {result.reject ? (
        <p className="reject warn">
          🚩 <strong>Low-confidence prediction.</strong> The model heads disagree
          on this image — treat the score as unreliable. Try a clear, side-on,
          full-body photo.
        </p>
      ) : (
        <p className="reject ok">✅ Model heads agree; prediction is within normal confidence.</p>
      )}

      {result.isDemo && (
        <p className="demo-note">
          Demo mode — this is a placeholder result, not a real model prediction.
          Wire a backend via <code>NEXT_PUBLIC_INFERENCE_API_URL</code> to enable
          live inference.
        </p>
      )}
    </div>
  );
}
