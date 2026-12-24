import { FormEvent, useState } from "react";
import { AskResult, askQuestion, errorColor } from "../api";
import SourceCard from "./CitationCard"; // file name kept: field/SEAMS.md lists it

// Source tradition: Gee's Bend quilts (improvised asymmetric block grids and housetop nested frames)
const GB_TITLE = "Layout adapted from Gee's Bend quilt block geometry";

// "local" is the non-field default: the old single-column layout stays as it was.
export default function AskPanel({ role = "local" }: { role?: string }) {
  const [question, setQuestion] = useState("");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<AskResult | null>(null);
  const [error, setError] = useState("");
  const split = role !== "local";
  const refused = result?.refused === true;

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!question.trim()) return;
    setError("");
    setLoading(true);
    setResult(null);
    try {
      const res = await askQuestion(question, sessionId);
      setResult(res);
      setSessionId(res.session_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  const confidenceColor = refused
    ? "var(--text-2)"
    : result?.low_confidence
      ? "var(--pigment-kola)"
      : "var(--accent)";

  return (
    <section className={split ? "housetop" : undefined} style={styles.section}>
      <div className={split ? "inner ask-grid" : undefined} title={split ? GB_TITLE : undefined}>
        <div className={split ? "block" : undefined}>
          <h2 style={styles.heading}>Ask a Question</h2>
          <form onSubmit={handleSubmit} style={styles.form}>
            <textarea
              style={styles.textarea}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask anything about your uploaded documents..."
              rows={3}
              required
            />
            <div style={styles.row}>
              <button style={styles.btn} type="submit" disabled={loading}>
                {loading ? "Thinking..." : "Ask"}
              </button>
              {sessionId && (
                <button
                  style={styles.resetBtn}
                  type="button"
                  onClick={() => { setSessionId(null); setResult(null); setQuestion(""); }}
                >
                  New session
                </button>
              )}
            </div>
          </form>
        </div>

        <div className={split ? "block" : undefined} style={split ? undefined : styles.stacked}>
          {loading && <p style={styles.status} role="status" aria-busy="true">Searching the documents...</p>}

          {error && <p style={{ ...styles.error, color: errorColor(error) }} role="alert">{error}</p>}

          {!result && !loading && !error && (
            <p style={styles.status}>No answer yet. Ask a question and the answer shows here, with its cited pages and sources.</p>
          )}

          {result && (
            <div
              style={{
                ...styles.resultBox,
                background: refused ? "var(--surface-2)" : "var(--surface)",
                color: refused ? "var(--text-2)" : "var(--text)",
              }}
            >
              <div style={styles.metaRow}>
                {split && <span style={styles.chip}>{role}</span>}
                <span style={styles.model}>{result.model}</span>
                <span style={{ ...styles.confidence, color: confidenceColor }}>
                  confidence: {Math.round(result.confidence * 100)}%
                  {!refused && result.low_confidence && " (low)"}
                </span>
                <span style={styles.chunks}>{result.chunks_used} chunk(s) used</span>
              </div>
              {!refused && result.citations.length > 0 && (
                <div style={styles.cited}>
                  <p style={styles.citedLabel}>Cited pages</p>
                  <ul style={styles.citedList} aria-label="Cited pages list">
                    {result.citations.map((c) => (
                      <li key={`${c.source_filename}:${c.page_number}`} style={styles.citedPage}>
                        {c.source_filename ? `${c.source_filename} p.${c.page_number}` : `p.${c.page_number}`}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              <p style={{ ...styles.answer, color: refused ? "var(--text-2)" : "var(--text)" }}>
                {result.answer}
              </p>
              {!refused && result.sources.length > 0 && (
                <details style={styles.sources}>
                  <summary style={styles.sourcesSummary}>Sources ({result.sources.length})</summary>
                  <div style={styles.sourceList}>
                    {result.sources.map((s, i) => (
                      <SourceCard key={i} source={s} index={i} />
                    ))}
                  </div>
                </details>
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

const styles: Record<string, React.CSSProperties> = {
  section: { marginBottom: "var(--space-4)" },
  heading: { fontSize: "var(--text-lg)", marginBottom: "var(--space-2)" },
  form: { display: "flex", flexDirection: "column", gap: "var(--space-1)" },
  textarea: {
    padding: "var(--space-1) var(--space-2)",
    border: "1px solid var(--border-strong)",
    borderRadius: "calc(var(--radius) / 2)",
    background: "var(--surface)",
    color: "var(--text)",
    fontSize: "var(--text-base)",
    resize: "vertical",
  },
  row: { display: "flex", gap: "var(--space-1)", flexWrap: "wrap" },
  btn: {
    minHeight: 44,
    padding: "var(--space-1) var(--space-3)",
    background: "var(--accent)",
    color: "var(--on-accent)",
    border: "none",
    borderRadius: "calc(var(--radius) / 2)",
    fontWeight: 600,
    fontSize: "var(--text-sm)",
    cursor: "pointer",
  },
  resetBtn: {
    minHeight: 44,
    padding: "var(--space-1) var(--space-2)",
    background: "none",
    color: "var(--text-2)",
    border: "1px solid var(--border-strong)",
    borderRadius: "calc(var(--radius) / 2)",
    fontSize: "var(--text-sm)",
    cursor: "pointer",
  },
  stacked: { marginTop: "var(--space-2)" },
  status: { color: "var(--text-2)", fontSize: "var(--text-sm)" },
  error: { fontSize: "var(--text-sm)", fontWeight: 500 },
  resultBox: {
    padding: "var(--space-2)",
    border: "1px solid var(--border)",
  },
  metaRow: {
    display: "flex",
    gap: "var(--space-1) var(--space-2)",
    marginBottom: "var(--space-2)",
    flexWrap: "wrap",
    alignItems: "center",
    fontFamily: "var(--font-mono)",
    fontSize: "var(--text-xs)",
  },
  chip: {
    padding: "0 var(--space-1)",
    border: "1px solid var(--border-strong)",
    borderRadius: "calc(var(--radius) / 2)",
    color: "var(--text-2)",
  },
  model: { color: "var(--text-2)", overflowWrap: "anywhere" },
  confidence: { fontWeight: 500 },
  chunks: { color: "var(--text-3)" },
  answer: {
    fontSize: "var(--text-base)",
    lineHeight: 1.6,
    maxWidth: "var(--measure)",
    whiteSpace: "pre-wrap",
    overflowWrap: "anywhere",
  },
  cited: { marginBottom: "var(--space-2)" },
  citedLabel: {
    fontSize: "var(--text-xs)",
    fontWeight: 600,
    color: "var(--text-2)",
    marginBottom: "var(--space-1)",
  },
  citedList: {
    display: "flex",
    flexWrap: "wrap",
    gap: "var(--space-1)",
    listStyle: "none",
    padding: 0,
    margin: 0,
  },
  citedPage: {
    padding: "0 var(--space-1)",
    border: "1px solid var(--border-strong)",
    borderRadius: "calc(var(--radius) / 2)",
    fontFamily: "var(--font-mono)",
    fontSize: "var(--text-xs)",
    color: "var(--text)",
    overflowWrap: "anywhere",
  },
  sources: { marginTop: "var(--space-2)" },
  sourcesSummary: {
    minHeight: 44,
    display: "flex",
    alignItems: "center",
    fontSize: "var(--text-xs)",
    fontWeight: 600,
    color: "var(--text-2)",
    cursor: "pointer",
  },
  sourceList: { display: "flex", flexDirection: "column", gap: "var(--space-1)" },
};
