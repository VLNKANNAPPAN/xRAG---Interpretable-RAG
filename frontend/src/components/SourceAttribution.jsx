function Contribution({ label, value, scale }) {
  return (
    <div className="mt-2">
      <div className="flex justify-between text-xs gap-3">
        <span>{label}</span>
        <span className="font-mono">
          {value >= 0 ? "+" : ""}
          {value.toFixed(4)}
        </span>
      </div>
      <div
        className="h-3 relative bg-slate-100 rounded mt-1"
        role="img"
        aria-label={`${label}: ${value.toFixed(4)}`}
      >
        <span
          className="absolute h-full border-l border-slate-400"
          style={{ left: "50%" }}
        />
        <span
          className={`absolute h-full rounded ${value >= 0 ? "bg-indigo-500" : "bg-rose-500"}`}
          style={{
            left: `${value >= 0 ? 50 : 50 - (50 * Math.abs(value)) / scale}%`,
            width: `${(50 * Math.abs(value)) / scale}%`,
          }}
        />
      </div>
    </div>
  );
}
export default function SourceAttribution({ explanation }) {
  if (!explanation) return null;
  const scale = Math.max(
    0.01,
    ...explanation.sources.flatMap((s) => [
      Math.abs(s.shap_value || 0),
      Math.abs(s.lime_value || 0),
    ]),
  );
  return (
    <section className="mt-6 border-t pt-5" aria-label="Source attribution">
      <h3 className="font-semibold text-indigo-800">
        Source attribution:{" "}
        {explanation.method === "both"
          ? "SHAP + LIME"
          : explanation.method.toUpperCase()}
      </h3>
      <p className="text-sm text-slate-600 mt-2">
        {explanation.mode === "claim_support_attribution"
          ? "Explains how the available passages affect the verifier's supported verdict for the original fixed claim."
          : "Explains how passages affect similarity to this published answer. Inspect actual subset claims because cosine similarity can miss contradictions."}{" "}
        These are score contributions, not confidence percentages.
      </p>
      {explanation.conditional && (
        <p className="text-sm bg-amber-50 p-3 rounded mt-2">
          Conditional attribution: {explanation.fixed_source_ids.length} other
          passages stayed fixed.
        </p>
      )}
      <div className="text-xs bg-indigo-50 rounded p-3 mt-3 space-y-1">
        <p>
          Baseline (selected groups absent): {explanation.baseline.toFixed(4)} |
          Full context: {explanation.full_context_score.toFixed(4)}
        </p>
        {explanation.shap && (
          <p>
            Exact SHAP reconstruction:{" "}
            {explanation.shap.reconstruction.toFixed(4)} | additivity error:{" "}
            {explanation.shap.additivity_error.toExponential(2)}
          </p>
        )}
        {explanation.lime && (
          <p>
            LIME weighted R-squared:{" "}
            {explanation.lime.weighted_r_squared.toFixed(4)} | full-context
            residual: {explanation.lime.full_context_residual.toFixed(4)}
          </p>
        )}
        <p>
          {explanation.coalition_count} measured subsets |{" "}
          {explanation.additional_generation_calls} additional generation calls
          | {explanation.duration_ms} ms
        </p>
        {explanation.verification_calls_attempted !== undefined && (
          <p>
            {explanation.verification_calls_attempted} verification attempts |{" "}
            {explanation.usage.total_tokens || 0} reported provider tokens
          </p>
        )}
      </div>
      <div className="space-y-4 mt-4">
        {explanation.sources.map((s) => (
          <div key={s.source_id} className="border rounded p-3">
            <p className="text-sm font-semibold break-words">
              {s.source}
              {s.page ? ` | page ${s.page}` : ""}
            </p>
            <p className="text-xs text-slate-500 break-all">{s.source_id}</p>
            {s.shap_value !== undefined && (
              <Contribution
                label="SHAP contribution"
                value={s.shap_value}
                scale={scale}
              />
            )}
            {s.lime_value !== undefined && (
              <Contribution
                label="LIME coefficient"
                value={s.lime_value}
                scale={scale}
              />
            )}
            <details className="mt-2 text-sm">
              <summary className="cursor-pointer">Read passage</summary>
              <p className="mt-2 whitespace-pre-wrap text-slate-600">
                {s.text}
              </p>
            </details>
          </div>
        ))}
      </div>
      <details className="mt-4 text-sm">
        <summary className="cursor-pointer font-semibold">
          Inspect every source subset and answer
        </summary>
        {explanation.coalitions.map((c) => (
          <div key={c.mask.join("")} className="border-t pt-2 mt-2">
            <p className="font-mono text-xs">
              Sources {c.mask.join(" ")} | score {c.score.toFixed(4)} |{" "}
              {c.outcome}
            </p>
            <p className="mt-1 whitespace-pre-wrap">
              {c.answer || "No answer"}
            </p>
          </div>
        ))}
      </details>
      <details className="mt-4 text-xs text-slate-600">
        <summary className="cursor-pointer font-semibold">
          Method and limitations
        </summary>
        <p className="mt-2 break-words">{explanation.score_definition}</p>
        <ul className="list-disc pl-4 mt-2 space-y-1">
          {explanation.limitations.map((item, i) => (
            <li key={i}>{item}</li>
          ))}
        </ul>
      </details>
    </section>
  );
}
