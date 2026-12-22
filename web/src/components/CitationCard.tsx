import { useState } from "react";
import { Citation } from "../api";

interface Props {
  citation: Citation;
  index: number;
}

export default function CitationCard({ citation, index }: Props) {
  const [open, setOpen] = useState(false);
  // A sheet range or a message has no page: the label stands as it is (RentRoll:2-11, msg:1).
  const place = citation.page_label || `p.${citation.page_number}`;

  return (
    <div style={styles.card}>
      <button style={styles.toggle} aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        <span style={styles.badge}>[{index + 1}]</span>
        <span style={styles.filename}>{citation.source_filename}</span>
        <span style={styles.where}>
          <span style={styles.page}>{place}</span>
          <span style={styles.chevron} aria-hidden="true">{open ? "▲" : "▼"}</span>
        </span>
      </button>
      {open && <p style={styles.snippet}>{citation.text_snippet}</p>}
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  card: {
    border: "1px solid var(--border)",
    background: "var(--surface)",
    overflow: "hidden",
  },
  toggle: {
    width: "100%",
    minHeight: 44,
    display: "flex",
    alignItems: "center",
    flexWrap: "wrap",
    gap: "var(--space-1)",
    padding: "var(--space-1) var(--space-2)",
    background: "var(--surface-2)",
    color: "var(--text)",
    border: "none",
    cursor: "pointer",
    textAlign: "left",
    fontSize: "var(--text-sm)",
  },
  badge: {
    fontFamily: "var(--font-mono)",
    fontSize: "var(--text-xs)",
    fontWeight: 500,
    color: "var(--accent)",
  },
  filename: { flex: "1 1 10rem", minWidth: 0, fontWeight: 500, overflowWrap: "anywhere" },
  // The label and the chevron wrap together, to the right edge.
  where: { display: "flex", gap: "var(--space-1)", marginLeft: "auto", flexShrink: 0 },
  page: { fontFamily: "var(--font-mono)", fontSize: "var(--text-xs)", color: "var(--text-2)" },
  chevron: { fontSize: "var(--text-xs)", color: "var(--text-3)" },
  snippet: {
    padding: "var(--space-1) var(--space-2)",
    fontSize: "var(--text-sm)",
    color: "var(--text-2)",
    lineHeight: 1.6,
    background: "var(--surface)",
    borderTop: "1px solid var(--border)",
    overflowWrap: "anywhere",
  },
};
