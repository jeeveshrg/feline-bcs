import type { Prediction } from "@/lib/api";

export function ResultCard({ result }: { result: Prediction }) {
  const agreementPct = Math.round(result.agreementScore * 100);
  const topScores = Object.entries(result.prob9)
    .sort(([, a], [, b]) => b - a)
    .slice(0, 3);

  return (
    <div className="card result" aria-live="polite">
      <div className="result-head">
        <div>
          <div className="result-label">Estimated BCS</div>
          <div className="result-score">{result.bcs.toFixed(1)} / 9</div>
        </div>
        <div className="result-group">{result.groupLabel}</div>
      </div>

      <div className="score-scale" aria-label={`Rounded score ${result.bcsRounded} of 9`}>
        <span>1</span>
        <div className="scale-track">
          <span
            className="scale-marker"
            style={{ left: `${((result.bcs - 1) / 8) * 100}%` }}
          />
        </div>
        <span>9</span>
      </div>
      <div className="scale-labels">
        <span>Thin</span>
        <span>Ideal</span>
        <span>Obese</span>
      </div>

      <div className="meter" role="img" aria-label={`Head agreement ${agreementPct}%`}>
        <div className="meter-fill" style={{ width: `${agreementPct}%` }} />
      </div>
      <div className="result-conf">
        Head agreement signal: {agreementPct}% | disagreement {result.disagreement.toFixed(2)} |
        TTA std {result.ttaStd.toFixed(2)}
      </div>

      {result.reject ? (
        <p className="reject warn">
          <strong>Low-confidence prediction.</strong> The model heads disagree
          on this image. Treat the score as unreliable and try a clear, side-on,
          full-body photo.
        </p>
      ) : (
        <p className="reject ok">Model heads agree within the normal operating range.</p>
      )}

      {topScores.length > 0 && (
        <div className="prob-list" aria-label="Top classifier probabilities">
          {topScores.map(([score, probability]) => (
            <div className="prob-row" key={score}>
              <span>BCS {score}</span>
              <strong>{Math.round(probability * 100)}%</strong>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
