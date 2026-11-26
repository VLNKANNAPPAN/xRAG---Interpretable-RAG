import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import SourceAttribution from "./components/SourceAttribution";
import { api, authHeaders, errorMessage } from "./api";

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [files, setFiles] = useState([]);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [key, setKey] = useState("");
  const [health, setHealth] = useState(null);
  const [agentMode, setAgentMode] = useState(false);
  const [explanationMethod, setExplanationMethod] = useState("none");
  const [explanationSources, setExplanationSources] = useState(3);
  const refresh = async () => {
    const response = await api.get("/documents", { headers: authHeaders(key) });
    setDocuments(response.data);
  };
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
  const upload = (event) => {
    event.preventDefault();
    run(async () => {
      const body = new FormData();
      for (const file of files) body.append("files", file);
      await api.post("/upload", body, { headers: authHeaders(key) });
      await refresh();
      setAnswer(null);
      setFiles([]);
      event.target.reset();
    });
  };
  const query = (event) => {
    event.preventDefault();
    setAnswer(null);
    run(async () => {
      const response = await api.post(
        agentMode ? "/agent/query" : "/query",
        {
          query: question,
          k:
            !agentMode && explanationMethod !== "none" ? explanationSources : 5,
          explanation_method: agentMode ? "none" : explanationMethod,
        },
        {
          headers: authHeaders(key),
          timeout: !agentMode && explanationMethod !== "none" ? 240000 : 120000,
        },
      );
      setAnswer(response.data);
    });
  };
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="bg-white border-b">
        <div className="max-w-6xl mx-auto p-6">
          <h1 className="text-2xl font-bold text-indigo-700">xRAG</h1>
          <p className="text-slate-600 mt-1">
            Document answers with inspectable source evidence
          </p>
        </div>
      </header>
      <main className="max-w-6xl mx-auto p-6 grid md:grid-cols-3 gap-6">
        <aside className="space-y-5">
          {health?.workspace_auth_enabled && (
            <section className="bg-white p-5 rounded-xl border">
              <label className="font-semibold" htmlFor="key">
                Workspace access key
              </label>
              <input
                id="key"
                type="password"
                value={key}
                onChange={(e) => setKey(e.target.value)}
                className="w-full border rounded p-2 mt-2"
                autoComplete="off"
              />
              <p className="text-xs text-slate-500 mt-2">
                Used for this session. Kept in memory.
              </p>
            </section>
          )}
          <section className="bg-white p-5 rounded-xl border">
            <h2 className="font-semibold">Knowledge base</h2>
            <form onSubmit={upload} className="space-y-3 mt-3">
              <label htmlFor="files" className="block text-sm">
                Upload text-based PDF or UTF-8 TXT (10 MB per file)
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
              <button
                disabled={busy || !files.length}
                className="bg-indigo-700 text-white rounded px-4 py-2 disabled:opacity-50"
              >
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
            <ul className="mt-3 text-sm space-y-2">
              {documents.map((d) => (
                <li key={d.id} className="break-words">
                  {d.filename}{" "}
                  <span className="text-slate-500">
                    ({d.num_chunks} chunks)
                  </span>
                </li>
              ))}
            </ul>
          </section>
          <section className="bg-indigo-50 p-5 rounded-xl text-sm">
            <h2 className="font-semibold">Reading the evidence</h2>
            <p className="mt-2">
              Check each cited excerpt against the answer. A matching quote
              confirms that the text exists in a source; it does not prove that
              the answer interprets it correctly.
            </p>
            <p className="mt-2">
              This is one shared workspace. Upload only documents approved for
              this workspace and your LLM provider.
            </p>
          </section>
        </aside>
        <section className="md:col-span-2 space-y-5">
          <form onSubmit={query} className="bg-white p-5 rounded-xl border">
            <label htmlFor="question" className="font-semibold">
              Ask your documents
            </label>
            <textarea
              id="question"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              maxLength={2000}
              rows={3}
              placeholder="What does the document say about...?"
              className="block w-full border rounded p-3 mt-3"
              disabled={busy}
            />
            <label className="block mt-3 text-sm">
              <input
                type="checkbox"
                checked={agentMode}
                onChange={(e) => setAgentMode(e.target.checked)}
                disabled={busy}
              />{" "}
              Use agent workflow to choose a document tool
            </label>
            {!agentMode && (
              <div className="mt-4 rounded border bg-slate-50 p-3">
                <label
                  htmlFor="explanation-method"
                  className="text-sm font-semibold block"
                >
                  Explain source contributions
                </label>
                <select
                  id="explanation-method"
                  value={explanationMethod}
                  onChange={(e) => setExplanationMethod(e.target.value)}
                  disabled={busy}
                  className="border rounded p-2 mt-2 text-sm w-full"
                >
                  <option value="none">Off - answer only</option>
                  <option value="shap">Exact SHAP</option>
                  <option value="lime">LIME</option>
                  <option value="both">SHAP + LIME</option>
                </select>
                {explanationMethod !== "none" && (
                  <>
                    <label
                      htmlFor="explanation-sources"
                      className="text-sm block mt-2"
                    >
                      Retrieved passages to explain
                    </label>
                    <select
                      id="explanation-sources"
                      value={explanationSources}
                      onChange={(e) =>
                        setExplanationSources(Number(e.target.value))
                      }
                      disabled={busy}
                      className="border rounded p-2 mt-1 text-sm"
                    >
                      {[1, 2, 3, 4].map((n) => (
                        <option key={n} value={n}>
                          {n} passage{n > 1 ? "s" : ""}
                        </option>
                      ))}
                    </select>
                    <p className="text-xs text-slate-600 mt-2">
                      Up to {Math.max(0, 2 ** explanationSources - 2)}{" "}
                      additional LLM calls to evaluate every subset. Both
                      methods share the same calls. Explanations measure answer
                      sensitivity, not factual correctness.
                    </p>
                  </>
                )}
              </div>
            )}
            <button
              disabled={busy || !question.trim()}
              className="bg-indigo-700 text-white rounded px-5 py-2 mt-3 disabled:opacity-50"
            >
              {busy ? "Working..." : "Ask question"}
            </button>
          </form>
          {error && (
            <div
              role="alert"
              className="bg-red-50 border border-red-200 p-4 rounded text-red-800"
            >
              {error}
            </div>
          )}
          {answer && (
            <article
              className="bg-white p-5 rounded-xl border"
              aria-live="polite"
            >
              <h2 className="text-lg font-semibold">
                {answer.refused
                  ? "Unable to answer from these sources"
                  : "Answer"}
              </h2>
              {answer.generation_mode === "extractive" && (
                <p className="bg-amber-50 p-3 rounded my-3 text-sm">
                  Extractive demo: these are retrieved excerpts, not an
                  LLM-generated answer.
                </p>
              )}
              <div className="markdown-content mt-3">
                {answer.refused ? (
                  answer.refusal_reasons.map((reason, i) => (
                    <p key={i}>{reason}</p>
                  ))
                ) : (
                  <ReactMarkdown>{answer.answer}</ReactMarkdown>
                )}
              </div>
              <h3 className="font-semibold mt-5">Cited evidence</h3>
              {answer.agent_trace && (
                <p className="text-xs text-slate-500 mt-2">
                  Workflow:{" "}
                  {answer.agent_trace
                    .map((s) => s.tool || s.step)
                    .join("  ->  ")}
                </p>
              )}
              <ol className="space-y-3 mt-3">
                {answer.citations.map((c, i) => (
                  <li
                    key={`${c.source_id}-${i}`}
                    className="border-l-4 border-indigo-200 pl-3"
                  >
                    <p className="text-sm font-semibold">
                      [{i + 1}] {c.source}
                      {c.page ? `  |  page ${c.page}` : ""}
                    </p>
                    <blockquote className="text-sm text-slate-600 whitespace-pre-wrap mt-1">
                      {c.quote}
                    </blockquote>
                  </li>
                ))}
              </ol>
              <details className="mt-5">
                <summary className="cursor-pointer text-sm text-indigo-700">
                  Inspect retrieved chunks
                </summary>
                {answer.top_chunks.map((c) => (
                  <div key={c.id} className="text-sm border-t mt-3 pt-3">
                    <p className="font-semibold">
                      {c.source} | similarity {c.similarity.toFixed(3)}
                    </p>
                    <p className="mt-1 text-slate-600">{c.text}</p>
                  </div>
                ))}
              </details>
              <SourceAttribution explanation={answer.explanation} />
              {answer.explanation_error && (
                <p
                  role="status"
                  className="text-sm bg-amber-50 p-3 rounded mt-4"
                >
                  The answer is available, but its explanation failed:{" "}
                  {answer.explanation_error}
                </p>
              )}
              <p className="text-xs text-slate-500 mt-5">
                Retrieval {answer.metrics.retrieval_ms} ms | total{" "}
                {answer.metrics.total_ms} ms
                {answer.usage.total_tokens
                  ? `  |  ${answer.usage.total_tokens} provider tokens`
                  : ""}
              </p>
              {answer.warnings.map((w, i) => (
                <p key={i} className="text-xs text-amber-800 mt-2">
                  {w}
                </p>
              ))}
            </article>
          )}
        </section>
      </main>
    </div>
  );
}
