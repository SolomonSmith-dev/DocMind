import { CSSProperties, useEffect, useState } from "react";
import { FormatCounts, IngestReportData, errorColor, fetchIngestReport } from "../api";

const GB_TITLE = "Layout adapted from Gee's Bend quilt block geometry";
// Two strips. Which formats sit in which strip is fixed. Every size comes from the report.
const STRIPS = [
  ["pdf_text", "pdf_scan", "docx"],
  ["eml", "xlsx", "txt"],
];
const LEDGER: [string, (c: FormatCounts) => number][] = [
  ["Found", (c) => c.found],
  ["Parsed", (c) => c.parsed],
  ["OCR'd", (c) => c.ocr],
  ["Deduped", (c) => c.deduped],
  ["Super­seded", (c) => c.superseded], // soft hyphen: the header may break on a narrow screen
  ["Failed", (c) => c.failed],
];

export default function IngestReport() {
  const [report, setReport] = useState<IngestReportData | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetchIngestReport()
      .then(setReport)
      .catch((err) => setError(err instanceof Error ? err.message : "Request failed"));
  }, []);

  if (error) {
    return <p style={{ ...styles.box, color: errorColor(error) }} role="alert">{error}</p>;
  }
  if (!report) {
    return <p style={styles.box} role="status" aria-busy="true">Loading the ingest report...</p>;
  }

  const found = (fmt: string) => report.by_format[fmt]?.found ?? 0;
  // A track needs a positive weight, so an empty format keeps a thin block.
  const weight = (n: number) => `${Math.max(n, 1)}fr`;
  const rowFound = (strip: string[]) => strip.reduce((sum, fmt) => sum + found(fmt), 0);
  const formats = Object.keys(report.by_format);

  return (
    <section>
      <h2 style={styles.heading}>Ingest report</h2>
      <p style={styles.sub}>What the drop contained and what the run did with it. Run {report.run_id}.</p>

      {/* Source tradition: Gee's Bend quilts (improvised asymmetric block grids and housetop nested frames) */}
      <div className="housetop">
        <div
          className="inner gb-strips"
          title={GB_TITLE}
          style={{ "--rows": STRIPS.map((s) => weight(rowFound(s))).join(" ") } as CSSProperties}
        >
          {STRIPS.map((strip) => (
            <div
              key={strip[0]}
              className="gb-strip"
              title={GB_TITLE}
              style={{ "--cols": strip.map((fmt) => weight(found(fmt))).join(" ") } as CSSProperties}
            >
              {strip.map((fmt) => (
                <div key={fmt} className="block">
                  <p style={styles.fmt}>{fmt}</p>
                  <p style={styles.count}>{found(fmt)}</p>
                  <p style={styles.fmt}>found</p>
                </div>
              ))}
            </div>
          ))}
        </div>
      </div>

      <div className="scroll" tabIndex={0} role="region" aria-label="Ledger by format" style={styles.scroll}>
        <table style={styles.table}>
          <caption style={styles.caption}>Ledger by format</caption>
          <thead>
            <tr>
              <th style={styles.th}>Format</th>
              {LEDGER.map(([label]) => (
                <th key={label} style={{ ...styles.th, ...styles.num }}>{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {formats.map((fmt) => (
              <tr key={fmt}>
                <td style={styles.td}>{fmt}</td>
                {LEDGER.map(([label, pick]) => (
                  <td key={label} style={{ ...styles.td, ...styles.num }}>{pick(report.by_format[fmt])}</td>
                ))}
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <td style={{ ...styles.td, fontWeight: 500 }}>all</td>
              {[
                report.totals.found,
                report.totals.parsed,
                report.totals.ocr_applied,
                report.totals.deduped_skipped,
                report.totals.superseded_flagged,
                report.totals.failed,
              ].map((n, i) => (
                <td key={i} style={{ ...styles.td, ...styles.num, fontWeight: 500 }}>{n}</td>
              ))}
            </tr>
          </tfoot>
        </table>
      </div>

      <h3 style={styles.h3}>Failures</h3>
      {report.failures.length === 0 ? (
        <p style={styles.line}>0 failures</p>
      ) : (
        <ul style={styles.list}>
          {report.failures.map((f, i) => (
            <li key={i} style={styles.line}>
              <span style={styles.code}>{f.reason_code}</span> {f.rel_path} ({f.format}): {f.detail}
            </li>
          ))}
        </ul>
      )}

      <h3 style={styles.h3}>ACL conflicts</h3>
      {report.acl_conflicts.length === 0 ? (
        <p style={styles.line}>0 conflicts</p>
      ) : (
        <ul style={styles.list}>
          {report.acl_conflicts.map((c, i) => (
            <li key={i} style={styles.line}>
              {c.paths.join(", ")}: resolved to {c.resolved_groups.join(", ")}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

const styles: Record<string, CSSProperties> = {
  box: {
    padding: "var(--space-2)",
    border: "1px solid var(--border-strong)",
    background: "var(--surface)",
    color: "var(--text-2)",
    fontSize: "var(--text-sm)",
    overflowWrap: "anywhere",
  },
  heading: { fontSize: "var(--text-xl)", marginBottom: "var(--space-1)" },
  sub: { color: "var(--text-2)", fontSize: "var(--text-sm)", marginBottom: "var(--space-3)", overflowWrap: "anywhere" },
  fmt: { fontFamily: "var(--font-mono)", fontSize: "var(--text-xs)", color: "var(--text-2)" },
  count: {
    fontFamily: "var(--font-mono)",
    fontVariantNumeric: "tabular-nums",
    fontSize: "var(--text-2xl)",
    fontWeight: 500,
    lineHeight: 1.2,
  },
  scroll: { margin: "var(--space-3) 0" },
  table: { borderCollapse: "collapse", width: "100%", fontSize: "var(--text-sm)" },
  caption: { textAlign: "left", fontWeight: 600, paddingBottom: "var(--space-1)" },
  // Tight cell padding: seven columns must fit in 358 px with no sideways scroll.
  th: {
    textAlign: "left",
    padding: "var(--space-1) calc(var(--space-1) / 2)",
    color: "var(--text-2)",
    fontSize: "var(--text-xs)",
    fontWeight: 500,
    borderBottom: "1px solid var(--border-strong)",
  },
  td: {
    padding: "var(--space-1) calc(var(--space-1) / 2)",
    fontSize: "var(--text-xs)",
    fontFamily: "var(--font-mono)",
    fontVariantNumeric: "tabular-nums",
    borderBottom: "1px solid var(--border)",
  },
  num: { textAlign: "right" },
  h3: { fontSize: "var(--text-lg)", margin: "var(--space-3) 0 var(--space-1)" },
  list: { listStyle: "none", display: "flex", flexDirection: "column", gap: "var(--space-1)" },
  line: { fontSize: "var(--text-sm)", overflowWrap: "anywhere" },
  code: { fontFamily: "var(--font-mono)", fontWeight: 500 },
};
