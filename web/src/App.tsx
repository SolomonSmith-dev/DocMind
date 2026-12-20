import { useEffect, useState } from "react";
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
    if (fieldMode && authConfig) {
      setPrincipal(null);
      // Local sign-out is already done; ending the Keycloak session is best effort.
      signout(authConfig).catch(() => undefined);
    } else {
      setAuthed(false);
    }
  }

  return (
    <div style={styles.root}>
      <header style={styles.header}>
        <span style={styles.logo}>DocMind</span>
        <button style={styles.logoutBtn} onClick={handleSignOut}>
          Sign out
        </button>
      </header>

      <main style={styles.main}>
        {!fieldMode && (
          <div style={styles.left}>
            <Upload onUploaded={() => setRefreshKey((k) => k + 1)} />
            <DocumentList refreshKey={refreshKey} />
          </div>
        )}
        <div style={styles.right}>
          <AskPanel />
        </div>
      </main>

      {/* Keyframe for spinner */}
      <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  root: { minHeight: "100vh", display: "flex", flexDirection: "column" },
  loading: { padding: "2rem", color: "#64748b", fontSize: 14 },
  header: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    padding: "14px 24px",
    background: "#fff",
    borderBottom: "1px solid #e2e8f0",
    position: "sticky",
    top: 0,
    zIndex: 10,
  },
  logo: { fontSize: 20, fontWeight: 700 },
  logoutBtn: {
    padding: "6px 14px",
    background: "none",
    border: "1px solid #e2e8f0",
    borderRadius: 6,
    cursor: "pointer",
    fontSize: 13,
    color: "#64748b",
  },
  main: {
    display: "flex",
    gap: "2rem",
    padding: "2rem 2rem",
    maxWidth: 1100,
    margin: "0 auto",
    width: "100%",
    flexWrap: "wrap",
  },
  left: { flex: "0 0 340px", minWidth: 280 },
  right: { flex: 1, minWidth: 320 },
};
