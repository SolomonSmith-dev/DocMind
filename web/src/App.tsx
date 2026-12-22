import { MouseEvent, useEffect, useState } from "react";
import {
  AuthConfig,
  Principal,
  fetchAuthConfig,
  fetchMe,
  logout,
  setAccessToken,
  setFieldMode,
  setOnUnauthorized,
} from "./api";
import AskPanel from "./components/AskPanel";
import DocumentList from "./components/DocumentList";
import IngestReport from "./components/IngestReport";
import Login from "./components/Login";
import Upload from "./components/Upload";
import { completeLogin, getCurrentToken, signout, subscribeTokenEvents } from "./oidc";

export default function App() {
  const [authConfig, setAuthConfig] = useState<AuthConfig | null>(null);
  const [startupError, setStartupError] = useState(false);
  const [authed, setAuthed] = useState(false);
  // Field mode only: undefined while the token is checked, null when signed out.
  const [principal, setPrincipal] = useState<Principal | null | undefined>(undefined);
  const [refreshKey, setRefreshKey] = useState(0);
  const [activeTab, setActiveTab] = useState<"ask" | "ingest">("ask");

  useEffect(() => {
    fetchAuthConfig()
      .then((config) => {
        setFieldMode(config.field_mode);
        setAuthed(!config.field_mode && !!sessionStorage.getItem("docmind_token"));
        setAuthConfig(config);
      })
      .catch(() => setStartupError(true));
  }, []);

  useEffect(() => {
    if (!authConfig?.field_mode) return;
    const config = authConfig;
    const signedOut = () => {
      setAccessToken(null);
      setPrincipal(null);
    };
    setOnUnauthorized(signedOut);
    const unsubscribe = subscribeTokenEvents(config, setAccessToken, signedOut);
    const token =
      window.location.pathname === config.oidc_redirect_path
        ? completeLogin(config).finally(() => window.history.replaceState({}, "", "/"))
        : getCurrentToken(config);
    token
      .then((t) => {
        if (!t) throw new Error("Not signed in");
        setAccessToken(t);
        return fetchMe();
      })
      .then(setPrincipal)
      .catch(signedOut);
    return () => {
      unsubscribe();
      setOnUnauthorized(null);
    };
  }, [authConfig]);

  const fieldMode = authConfig?.field_mode ?? false;

  if ((!authConfig && !startupError) || (fieldMode && principal === undefined)) {
    return <p style={styles.loading} role="status" aria-busy="true">Loading...</p>;
  }

  if (fieldMode ? !principal : !authed) {
    return (
      <Login authConfig={authConfig} startupError={startupError} onLogin={() => setAuthed(true)} />
    );
  }

  function handleSignOut() {
    logout();
    setActiveTab("ask");
    if (fieldMode && authConfig) {
      setPrincipal(null);
      // Local sign-out is already done; ending the Keycloak session is best effort.
      signout(authConfig).catch(() => undefined);
    } else {
      setAuthed(false);
    }
  }

  const role = principal?.role ?? "local";
  const isManager = principal?.role === "managers";
  const tab = (name: "ask" | "ingest") => ({
    href: `#${name}`,
    role: "tab",
    "aria-selected": activeTab === name,
    onClick: (e: MouseEvent) => {
      e.preventDefault();
      setActiveTab(name);
    },
  });

  return (
    <div style={styles.root}>
      <header className="app-bar" style={styles.header}>
        <span style={styles.logo}>DocMind</span>
        <button style={styles.logoutBtn} onClick={handleSignOut}>
          Sign out
        </button>
      </header>

      {fieldMode && (
        <nav className="tabs" role="tablist" aria-label="Sections">
          <a {...tab("ask")}>Ask</a>
          {isManager && <a {...tab("ingest")}>Ingest Report</a>}
        </nav>
      )}

      <main className="app-main" style={styles.main}>
        {!fieldMode && (
          <div style={styles.left}>
            <Upload onUploaded={() => setRefreshKey((k) => k + 1)} />
            <DocumentList refreshKey={refreshKey} />
          </div>
        )}
        <div style={styles.right}>
          <div hidden={activeTab !== "ask"}>
            <AskPanel role={role} />
          </div>
          {activeTab === "ingest" && isManager && <IngestReport />}
        </div>
      </main>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  root: { minHeight: "100vh", display: "flex", flexDirection: "column" },
  loading: { padding: "var(--space-4)", color: "var(--text-2)", fontSize: "var(--text-sm)" },
  header: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    background: "var(--surface)",
    borderBottom: "1px solid var(--border)",
    position: "sticky",
    top: 0,
    zIndex: 10,
  },
  logo: { fontFamily: "var(--font-display)", fontSize: "var(--text-lg)", fontWeight: 600 },
  logoutBtn: {
    minHeight: 44,
    padding: "var(--space-1) var(--space-2)",
    background: "none",
    border: "1px solid var(--border-strong)",
    borderRadius: "calc(var(--radius) / 2)",
    cursor: "pointer",
    fontSize: "var(--text-sm)",
    color: "var(--text-2)",
  },
  main: {
    display: "flex",
    gap: "var(--space-4)",
    flexWrap: "wrap",
  },
  left: { flex: "0 0 340px", minWidth: 280 },
  right: { flex: 1, minWidth: 320 },
};
