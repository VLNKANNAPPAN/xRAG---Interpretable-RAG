import { useEffect, useState } from "react";
import { api, authHeaders, errorMessage } from "../api";
import SourceAttribution from "./SourceAttribution";

export default function ExperimentPanel({ detail, accessKey }) {
  const [mode, setMode] = useState("generator_sensitivity");
  const [selected, setSelected] = useState(
    detail.snapshot.generation_source_ids.slice(0, 4),
  );
  const [grouped, setGrouped] = useState(false);
  const [claimId, setClaimId] = useState(
    detail.answer.published_claims[0].claim.claim_id,
  );
  const [job, setJob] = useState(null);
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const pending = job && ["queued", "running"].includes(job.state);
  const allowed =
    mode === "generator_sensitivity"
      ? detail.snapshot.generation_source_ids
      : detail.snapshot.verification_source_ids;
  const features = grouped ? 1 : selected.length;
  const fixed = allowed.length - selected.length;
  useEffect(() => {
    let cancelled = false;
    const restore = async () => {
      try {
        const listed = await api.get(
          `/answers/${detail.answer.answer_id}/explanations`,
          { headers: authHeaders(accessKey) },
        );
        if (!listed.data.length || cancelled) return;
        const response = await api.get(`/explanations/${listed.data[0].id}`, {
          headers: authHeaders(accessKey),
        });
        if (!cancelled) setJob((current) => current || response.data);
      } catch (e) {
        if (!cancelled) setError(errorMessage(e));
      }
    };
    restore();
    return () => {
      cancelled = true;
    };
  }, [detail.answer.answer_id, accessKey]);
  useEffect(() => {
    if (!pending) return;
    let cancelled = false;
    const timer = setTimeout(async () => {
      try {
        const response = await api.get(
          `/explanations/${encodeURIComponent(job.id)}`,
          { headers: authHeaders(accessKey) },
        );
        if (!cancelled) setJob(response.data);
      } catch (e) {
        if (!cancelled) {
          setError(errorMessage(e));
          setJob((old) => ({ ...old, state: "polling_paused" }));
        }
      }
    }, 1500);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [pending, job, accessKey]);
  const start = async () => {
    setSubmitting(true);
    setError("");
    try {
      const response = await api.post(
        `/answers/${detail.answer.answer_id}/explanations`,
        {
          mode,
          groups: grouped ? [selected] : selected.map((s) => [s]),
          claim_id: mode === "claim_support_attribution" ? claimId : null,
        },
        { headers: authHeaders(accessKey) },
      );
      setJob({ id: response.data.id, state: "queued" });
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setSubmitting(false);
    }
  };
  return (
    <section
      className="border-t mt-6 pt-5"
      aria-label="Optional source experiments"
    >
      <h3 className="font-semibold">Optional source experiments</h3>
      <p className="text-sm text-slate-600 mt-2">
        The saved answer stays available while an experiment runs. Inputs come
        from this answer's original evidence snapshot.
      </p>
      <label className="text-sm block mt-3">
        Experiment
        <select
          className="block border rounded p-2 mt-1 w-full"
          value={mode}
          disabled={pending || submitting}
          onChange={(e) => {
            setMode(e.target.value);
            setSelected(
              (e.target.value === "generator_sensitivity"
                ? detail.snapshot.generation_source_ids
                : detail.snapshot.verification_source_ids
              ).slice(0, 4),
            );
          }}
        >
          <option value="generator_sensitivity">Generator sensitivity</option>
          <option value="claim_support_attribution">
            Claim support attribution
          </option>
        </select>
      </label>
      {mode === "claim_support_attribution" && (
        <label className="text-sm block mt-3">
          Original claim
          <select
            value={claimId}
            onChange={(e) => setClaimId(e.target.value)}
            className="block border rounded p-2 w-full"
            disabled={pending || submitting}
          >
            {[
              ...detail.answer.published_claims,
              ...detail.answer.withheld_claims,
            ].map((c) => (
              <option key={c.claim.claim_id} value={c.claim.claim_id}>
                {c.claim.text}
              </option>
            ))}
          </select>
        </label>
      )}
      <fieldset className="mt-3 space-y-2" disabled={pending || submitting}>
        <legend className="text-sm font-semibold">Passages to vary</legend>
        {allowed.map((id) => {
          const source = detail.snapshot.sources.find((s) => s.id === id);
          return (
            <label key={id} className="block text-sm">
              <input
                type="checkbox"
                checked={selected.includes(id)}
                onChange={(e) =>
                  setSelected(
                    e.target.checked
                      ? [...selected, id]
                      : selected.filter((s) => s !== id),
                  )
                }
              />{" "}
              {source.source} | page {source.metadata.page || "unknown"}{" "}
              <span className="text-xs text-slate-500">({id.slice(-8)})</span>
            </label>
          );
        })}
        <label className="block text-sm pt-2">
          <input
            type="checkbox"
            checked={grouped}
            onChange={(e) => setGrouped(e.target.checked)}
          />{" "}
          Treat selected passages as one group
        </label>
      </fieldset>
      <p className="text-xs mt-3 text-slate-600">
        {fixed
          ? `Conditional attribution: ${fixed} other passages stay fixed.`
          : "All passages in this experiment's original context are varied."}{" "}
        Exact SHAP uses at most four groups.
      </p>
      <p className="text-xs mt-1 text-slate-600">
        {mode === "generator_sensitivity"
          ? `Up to ${Math.max(0, 2 ** features - 1 - (fixed === 0 ? 1 : 0))} additional generation calls, plus verification calls.`
          : "The original claim is held fixed; additional verifier calls assess the available evidence."}{" "}
        Calls and tokens are reported separately from the answer.
      </p>
      <button
        onClick={start}
        disabled={submitting || pending || !selected.length || features > 4}
        className="mt-3 bg-indigo-700 text-white rounded px-4 py-2 disabled:opacity-50"
      >
        {pending ? `Experiment ${job.state}…` : "Run source experiment"}
      </button>
      {job && (
        <p className="text-xs mt-2 text-slate-500 break-all">
          Job {job.id} | {job.state}
          {job.request?.mode ? ` | ${job.request.mode.replaceAll("_", " ")}` : ""}
        </p>
      )}
      {job?.state === "polling_paused" && (
        <button
          onClick={() => {
            setError("");
            setJob({ ...job, state: "queued" });
          }}
          className="text-indigo-700 underline text-sm mt-2"
        >
          Resume status checks
        </button>
      )}
      {(error || job?.error) && (
        <p role="status" className="text-sm bg-amber-50 p-3 rounded mt-3">
          {error || job.error} The original answer is still available.
        </p>
      )}
      {job?.state === "completed" && (
        <SourceAttribution explanation={job.result} />
      )}
    </section>
  );
}
