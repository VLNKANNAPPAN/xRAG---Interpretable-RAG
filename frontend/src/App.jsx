import { useEffect, useState } from "react";
import { api, authHeaders, errorMessage } from "./api";
import ExperimentPanel from "./components/ExperimentPanel";

const panel = "bg-white p-5 rounded-xl border border-slate-200";
const button = "bg-indigo-700 text-white rounded px-4 py-2 disabled:opacity-50";
const input = "w-full border rounded p-2 mt-1 bg-white";

function ClaimCard({ assessed, index, sources, openPage, withheld = false }) {
  const { claim, verification } = assessed;
  return (
    <section
      className={`border rounded-lg p-4 mt-3 ${withheld ? "bg-amber-50" : "bg-white"}`}
    >
      <div className="flex justify-between gap-3 items-start">
        <p className="font-medium">
          {index ? `[${index}] ` : ""}
          {claim.text}
        </p>
        <span
          className={`text-xs px-2 py-1 rounded shrink-0 ${withheld ? "bg-amber-100 text-amber-900" : "bg-emerald-100 text-emerald-900"}`}
        >
          {verification.status.replaceAll("_", " ")}
        </span>
      </div>
      <p className="text-sm mt-2 text-slate-600">{verification.reason}</p>
      {verification.relevant_spans.map((span, i) => {
        const source = sources.find((s) => s.id === span.passage_id);
        const version = source?.metadata.version || {};
        return (
          <div
            key={`${span.passage_id}-${span.start}-${i}`}
            className={`border-l-4 pl-3 mt-4 ${span.role === "contradiction" ? "border-rose-300" : "border-indigo-200"}`}
          >
            <p className="text-xs font-semibold">
              {source?.source || span.passage_id}{" "}
              {source?.metadata.page ? `| page ${source.metadata.page}` : ""} |{" "}
              {span.role}
            </p>
            <blockquote className="text-sm text-slate-700 whitespace-pre-wrap mt-1">
              {span.quote}
            </blockquote>
            <p className="text-xs text-slate-500 mt-2">
              Effective: {version.effective_from || "unknown"} to{" "}
              {version.effective_to || "unspecified"}
              {version.jurisdiction ? ` | ${version.jurisdiction}` : ""}
              {version.scope ? ` | ${version.scope}` : ""} | Authority:{" "}
              {version.authority || "unknown"}
            </p>
            {source?.metadata.alignment === "retained_page_text" && (
              <button
                type="button"
                className="text-sm text-indigo-700 underline mt-2"
                onClick={() => openPage(source, span)}
              >
                Open source page
              </button>
            )}
            <details className="text-xs mt-2 text-slate-500">
              <summary className="cursor-pointer">
                Version and verification details
              </summary>
              <p className="break-all mt-1">
                Version: {version.version_id || "legacy"} | Passage:{" "}
                {span.passage_id}
              </p>
              <p>
                Span: characters {span.start}–{span.end} of retained passage
              </p>
              {version.supersedes_version_id && (
                <p>Supersedes: {version.supersedes_version_id}</p>
              )}
              {version.effective_date_provenance && (
                <p>Date provenance: {version.effective_date_provenance}</p>
              )}
              {version.authority_provenance && (
                <p>Authority provenance: {version.authority_provenance}</p>
              )}
              <p>
                Verifier: {verification.verifier_id} /{" "}
                {verification.verifier_version}
              </p>
              <pre className="whitespace-pre-wrap mt-1">
                {JSON.stringify(verification.deterministic_checks, null, 2)}
              </pre>
            </details>
          </div>
        );
      })}
    </section>
  );
}

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [files, setFiles] = useState([]);
  const [question, setQuestion] = useState("");
  const [detail, setDetail] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [key, setKey] = useState("");
  const [health, setHealth] = useState(null);
  const [filters, setFilters] = useState({});
  const [method, setMethod] = useState("dense");
  const [facets, setFacets] = useState("");
  const [metadata, setMetadata] = useState({});
  const [page, setPage] = useState(null);
  const [savedId, setSavedId] = useState(
    () => new URLSearchParams(window.location.search).get("answer") || "",
  );
  useEffect(() => {
    api
      .get("/health")
      .then((r) => setHealth(r.data))
      .catch(() => setError("Backend is unavailable."));
  }, []);
  const run = async (action) => {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };
  const refresh = async () =>
    setDocuments(
      (await api.get("/documents", { headers: authHeaders(key) })).data,
    );
  const upload = (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    run(async () => {
      const body = new FormData();
      for (const file of files) body.append("files", file);
      const supplied = Object.fromEntries(
        Object.entries(metadata).filter(([, v]) => v),
      );
      body.append(
        "metadata_json",
        JSON.stringify(
          Object.fromEntries(files.map((f) => [f.name, supplied])),
        ),
      );
      await api.post("/upload", body, { headers: authHeaders(key) });
      await refresh();
      setFiles([]);
      form.reset();
    });
  };
  const query = (event) => {
    event.preventDefault();
    setDetail(null);
    setPage(null);
    run(async () => {
      let response;
      try {
        response = await api.post(
          "/v1/query",
          {
            query: question,
            k: 5,
            retrieval_method: method,
            filters: Object.fromEntries(
              Object.entries(filters).filter(([, v]) => v),
            ),
            requested_facets: facets
              .split("\n")
              .map((s) => s.trim())
              .filter(Boolean),
          },
          { headers: authHeaders(key), timeout: 180000 },
        );
      } catch (e) {
        if (e.response?.data?.answer?.status === "failed")
          response = e.response;
        else throw e;
      }
      setDetail(response.data);
      setSavedId(response.data.answer.answer_id);
      window.history.replaceState(
        null,
        "",
        `?answer=${encodeURIComponent(response.data.answer.answer_id)}`,
      );
    });
  };
  const openPage = (source, span) =>
    run(async () => {
      const response = await api.get(
        `/documents/${encodeURIComponent(source.doc_id)}/pages/${source.metadata.page}`,
        { headers: authHeaders(key) },
      );
      setPage({
        ...response.data,
        filename: source.source,
        start: source.metadata.start + span.start,
        end: source.metadata.start + span.end,
      });
    });
  const answer = detail?.answer;
  const pageCharacters = page ? Array.from(page.text) : [];
  const titles = {
    answered: "Answer with supporting evidence",
    partial: "Partial answer",
    abstained: "Insufficient evidence",
    failed: "Answer unavailable",
  };
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="bg-white border-b">
        <div className="max-w-7xl mx-auto p-6">
          <h1 className="text-2xl font-bold text-indigo-700">xRAG</h1>
          <p className="text-slate-600 mt-1">
            Document answers you can inspect, one claim at a time
          </p>
          {health?.demo_fixture && (
            <p className="text-amber-800 mt-2">
              Offline demonstration: fixture responses, no live semantic model.
            </p>
          )}
        </div>
      </header>
      <main className="max-w-7xl mx-auto p-6 grid lg:grid-cols-3 gap-6">
        <aside className="space-y-5">
          {health?.workspace_auth_enabled && (
            <section className={panel}>
              <label htmlFor="key" className="font-semibold">
                Workspace access key
              </label>
              <input
                id="key"
                type="password"
                value={key}
                onChange={(e) => setKey(e.target.value)}
                className={input}
                autoComplete="off"
              />
              <p className="text-xs text-slate-500 mt-2">
                Kept in memory for this session.
              </p>
            </section>
          )}
          <section className={panel}>
            <h2 className="font-semibold">Document versions</h2>
            <form onSubmit={upload} className="space-y-3 mt-3">
              <label htmlFor="files" className="block text-sm">
                Text-based PDF or UTF-8 TXT, up to 10 MB each
              </label>
              <input
                id="files"
                type="file"
                multiple
                accept=".pdf,.txt"
                onChange={(e) => setFiles([...e.target.files])}
                disabled={busy}
                className="w-full text-sm"
              />
              <details className="text-sm">
                <summary className="cursor-pointer text-indigo-700">
                  Dates, scope and provenance (optional)
                </summary>
                <p className="text-xs mt-2 text-slate-600">
                  Enter only known metadata. These values apply to every file in
                  this upload; upload versions separately when values differ.
                </p>
                {[
                  ["document_id", "Document family ID"],
                  ["title", "Title"],
                  ["jurisdiction", "Jurisdiction"],
                  ["scope", "Scope"],
                  ["supersedes_version_id", "Superseded version ID"],
                  ["authority", "Source authority (leave blank if unknown)"],
                  [
                    "authority_provenance",
                    "Where the authority metadata came from",
                  ],
                  [
                    "effective_date_provenance",
                    "Where the effective dates came from",
                  ],
                ].map(([name, label]) => (
                  <label key={name} className="block mt-2">
                    {label}
                    <input
                      className={input}
                      value={metadata[name] || ""}
                      onChange={(e) =>
                        setMetadata({ ...metadata, [name]: e.target.value })
                      }
                    />
                  </label>
                ))}
                {[
                  ["effective_from", "Effective from"],
                  ["effective_to", "Effective to"],
                ].map(([name, label]) => (
                  <label key={name} className="block mt-2">
                    {label}
                    <input
                      type="date"
                      className={input}
                      value={metadata[name] || ""}
                      onChange={(e) =>
                        setMetadata({ ...metadata, [name]: e.target.value })
                      }
                    />
                  </label>
                ))}
              </details>
              <button disabled={busy || !files.length} className={button}>
                Upload documents
              </button>
            </form>
            <button
              onClick={() => run(refresh)}
              disabled={busy}
              className="mt-4 text-indigo-700 underline text-sm"
            >
              Refresh document list
            </button>
            <ul className="mt-3 space-y-3 text-sm">
              {documents.map((d) => (
                <li key={d.id} className="border-t pt-2 break-words">
                  <p className="font-medium">
                    {d.filename}{" "}
                    <span className="text-slate-500">
                      ({d.num_chunks} chunks)
                    </span>
                  </p>
                  <p className="text-xs text-slate-500 break-all">{d.id}</p>
                  <p className="text-xs text-slate-500">
                    {d.version?.effective_from || "Effective date unknown"}
                    {d.version?.jurisdiction
                      ? ` | ${d.version.jurisdiction}`
                      : ""}
                  </p>
                  <button
                    className="text-xs text-rose-700 underline mt-1"
                    disabled={busy}
                    onClick={() => {
                      if (
                        window.confirm(
                          `Remove ${d.filename}, this version's page text, and saved answers that use it?`,
                        )
                      )
                        run(async () => {
                          await api.delete(
                            `/documents/${encodeURIComponent(d.id)}`,
                            { headers: authHeaders(key) },
                          );
                          await refresh();
                          if (
                            detail?.snapshot.sources.some(
                              (s) => s.doc_id === d.id,
                            )
                          ) {
                            setDetail(null);
                            setPage(null);
                            setSavedId("");
                            window.history.replaceState(
                              null,
                              "",
                              window.location.pathname,
                            );
                          }
                        });
                    }}
                  >
                    Remove version
                  </button>
                </li>
              ))}
            </ul>
          </section>
          <section className="bg-indigo-50 p-5 rounded-xl text-sm">
            <h2 className="font-semibold">Reading the evidence</h2>
            <p className="mt-2">
              A supported verdict describes this verifier's assessment of the
              cited evidence. Source authority and external factual truth remain
              separate. Open the source pages to check qualifiers and
              applicability.
            </p>
            <p className="mt-2">
              This is one shared workspace. Upload documents approved for this
              workspace and your model provider.
            </p>
          </section>
        </aside>
        <section className="lg:col-span-2 space-y-5">
          <form onSubmit={query} className={panel}>
            <label htmlFor="question" className="font-semibold">
              Ask your documents
            </label>
            <textarea
              id="question"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              maxLength={2000}
              rows={3}
              placeholder="What does the policy say about…?"
              className={input}
              disabled={busy}
            />
            <details className="mt-3 text-sm">
              <summary className="cursor-pointer text-indigo-700">
                Question scope and retrieval
              </summary>
              <label className="block mt-3">
                Relevant on date
                <input
                  type="date"
                  className={input}
                  value={filters.as_of || ""}
                  onChange={(e) =>
                    setFilters({ ...filters, as_of: e.target.value })
                  }
                />
              </label>
              <p className="text-xs text-slate-500 mt-1">
                A date filter includes only versions with traceable effective
                dates.
              </p>
              {[
                ["version_id", "Exact version ID"],
                ["document_id", "Document family ID"],
                ["jurisdiction", "Jurisdiction"],
                ["scope", "Scope"],
              ].map(([name, label]) => (
                <label key={name} className="block mt-2">
                  {label}
                  <input
                    className={input}
                    value={filters[name] || ""}
                    onChange={(e) =>
                      setFilters({ ...filters, [name]: e.target.value })
                    }
                  />
                </label>
              ))}
              <label className="block mt-2">
                Parts of the question to cover (one per line)
                <textarea
                  className={input}
                  rows={2}
                  value={facets}
                  onChange={(e) => setFacets(e.target.value)}
                />
              </label>
              <label className="block mt-2">
                Retrieval method
                <select
                  className={input}
                  value={method}
                  onChange={(e) => setMethod(e.target.value)}
                >
                  <option value="dense">Dense baseline</option>
                  <option value="hybrid">Dense + lexical fusion</option>
                </select>
              </label>
            </details>
            <button
              disabled={busy || !question.trim()}
              className={`${button} mt-4`}
            >
              {busy ? "Checking evidence…" : "Ask question"}
            </button>
          </form>
          <form
            className={`${panel} flex flex-wrap gap-3 items-end`}
            onSubmit={(e) => {
              e.preventDefault();
              run(async () => {
                const response = await api.get(
                  `/answers/${encodeURIComponent(savedId)}`,
                  { headers: authHeaders(key) },
                );
                setDetail(response.data);
                setQuestion(response.data.answer.original_question);
                window.history.replaceState(
                  null,
                  "",
                  `?answer=${encodeURIComponent(response.data.answer.answer_id)}`,
                );
                setPage(null);
              });
            }}
          >
            <label className="flex-1 text-sm" htmlFor="saved-answer">
              Open a saved answer
              <input
                id="saved-answer"
                value={savedId}
                onChange={(e) => setSavedId(e.target.value)}
                className={input}
              />
            </label>
            <button className={button} disabled={busy || !savedId}>
              Open answer
            </button>
          </form>
          {error && (
            <div
              role="alert"
              className="bg-rose-50 border border-rose-200 p-4 rounded text-rose-900"
            >
              {error}
            </div>
          )}
          {answer && (
            <article className={panel} aria-live="polite">
              <div className="flex justify-between gap-3">
                <h2 className="text-xl font-semibold">
                  {titles[answer.status]}
                </h2>
                <span className="text-sm text-slate-500">{answer.status}</span>
              </div>
              <p className="mt-3 text-sm text-slate-600">
                Question: {answer.original_question}
              </p>
              {answer.failure_reason && (
                <p role="alert" className="mt-3 text-rose-800">
                  {answer.failure_reason}
                </p>
              )}
              {answer.unmet_facets.length > 0 && (
                <section className="mt-3 p-3 rounded bg-amber-50">
                  <h3 className="font-semibold text-sm">Unanswered parts</h3>
                  <ul className="list-disc pl-5 text-sm mt-1">
                    {answer.unmet_facets.map((f) => (
                      <li key={f}>{f}</li>
                    ))}
                  </ul>
                </section>
              )}
              {answer.published_claims.map((c, i) => (
                <ClaimCard
                  key={c.claim.claim_id}
                  assessed={c}
                  index={i + 1}
                  sources={detail.snapshot.sources}
                  openPage={openPage}
                />
              ))}
              {answer.withheld_claims.length > 0 && (
                <details className="mt-5">
                  <summary className="text-sm text-amber-900 cursor-pointer font-semibold">
                    Withheld claim diagnostics — not published (
                    {answer.withheld_claims.length})
                  </summary>
                  {answer.withheld_claims.map((c) => (
                    <ClaimCard
                      key={c.claim.claim_id}
                      assessed={c}
                      sources={detail.snapshot.sources}
                      openPage={openPage}
                      withheld
                    />
                  ))}
                </details>
              )}
              <details className="mt-5 text-sm">
                <summary className="cursor-pointer text-indigo-700">
                  Retrieval and run diagnostics
                </summary>
                <p className="mt-2">
                  Saved corpus revision {detail.snapshot.corpus_revision} |{" "}
                  {detail.snapshot.retrieval_method} |{" "}
                  {answer.stage_timings_ms.total} ms
                </p>
                <p className="text-xs break-all mt-1">
                  Answer {answer.answer_id} | Evidence snapshot{" "}
                  {detail.snapshot.snapshot_id}
                </p>
                <pre className="whitespace-pre-wrap text-xs mt-2">
                  {JSON.stringify(
                    {
                      usage: answer.usage,
                      stage_timings_ms: answer.stage_timings_ms,
                    },
                    null,
                    2,
                  )}
                </pre>
                {detail.snapshot.sources.map((s) => (
                  <details key={s.id} className="mt-3 border-t pt-2">
                    <summary className="cursor-pointer">
                      {s.source} | similarity {s.similarity.toFixed(3)}
                      {detail.snapshot.generation_source_ids.includes(s.id)
                        ? " | generation context"
                        : " | conflict-check candidate"}
                    </summary>
                    <p className="mt-2 whitespace-pre-wrap text-slate-600">
                      {s.text}
                    </p>
                  </details>
                ))}
              </details>
              {answer.warnings.map((w) => (
                <p key={w} className="text-xs text-slate-600 mt-3">
                  {w}
                </p>
              ))}
              {["answered", "partial"].includes(answer.status) && (
                <ExperimentPanel
                  key={answer.answer_id}
                  detail={detail}
                  accessKey={key}
                />
              )}
            </article>
          )}
          {page && (
            <section className={panel} aria-label="Source page">
              <div className="flex justify-between gap-3">
                <h2 className="font-semibold">
                  {page.filename} | page {page.page}
                </h2>
                <button
                  className="text-indigo-700 underline text-sm"
                  onClick={() => setPage(null)}
                >
                  Close page
                </button>
              </div>
              <pre className="font-sans whitespace-pre-wrap mt-4 max-h-96 overflow-auto text-sm">
                {pageCharacters.slice(0, page.start).join("")}
                <mark>
                  {pageCharacters.slice(page.start, page.end).join("")}
                </mark>
                {pageCharacters.slice(page.end).join("")}
              </pre>
            </section>
          )}
        </section>
      </main>
    </div>
  );
}
