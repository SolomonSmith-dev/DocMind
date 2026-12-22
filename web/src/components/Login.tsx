import { FormEvent, ReactNode, useState } from "react";
import { AuthConfig, errorColor, login } from "../api";
import { startLogin } from "../oidc";

interface Props {
  authConfig: AuthConfig | null;
  startupError: boolean;
  onLogin: () => void;
}

function Shell({ children }: { children: ReactNode }) {
  return (
    <div style={styles.wrapper}>
      <div className="housetop" style={styles.card}>
        <div className="inner" style={styles.inner}>
          <h1 style={styles.title}>DocMind</h1>
          {children}
        </div>
      </div>
    </div>
  );
}

export default function Login({ authConfig, startupError, onLogin }: Props) {
  const [username, setUsername] = useState("demo");
  const [password, setPassword] = useState("demo1234");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  if (startupError || !authConfig) {
    return (
      <Shell>
        <p style={{ ...styles.error, color: "var(--pigment-kola)" }} role="alert">
          FAIL: Could not load auth configuration.
        </p>
      </Shell>
    );
  }

  if (authConfig.field_mode) {
    const config = authConfig;
    async function handleSso() {
      setError("");
      setLoading(true);
      try {
        await startLogin(config);
      } catch {
        setError("FAIL: Could not reach the sign-in service.");
        setLoading(false);
      }
    }
    return (
      <Shell>
        <p style={styles.sub}>RAG-powered document Q&amp;A</p>
        <div style={styles.form}>
          {error && <p style={{ ...styles.error, color: errorColor(error) }} role="alert">{error}</p>}
          <button style={styles.btn} type="button" onClick={handleSso} disabled={loading}>
            {loading ? "Redirecting..." : "Sign in with Harbor Ridge SSO"}
          </button>
        </div>
      </Shell>
    );
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      await login(username, password);
      onLogin();
    } catch {
      setError("Invalid username or password.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <Shell>
      <p style={styles.sub}>RAG-powered document Q&amp;A</p>
      <form onSubmit={handleSubmit} style={styles.form}>
        <label style={styles.label}>
          Username
          <input
            style={styles.input}
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            autoComplete="username"
            required
          />
        </label>
        <label style={styles.label}>
          Password
          <input
            style={styles.input}
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            autoComplete="current-password"
            required
          />
        </label>
        {error && <p style={{ ...styles.error, color: errorColor(error) }}>{error}</p>}
        <button style={styles.btn} type="submit" disabled={loading}>
          {loading ? "Signing in..." : "Sign in"}
        </button>
      </form>
    </Shell>
  );
}

const styles: Record<string, React.CSSProperties> = {
  wrapper: {
    minHeight: "100vh",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    padding: "var(--space-2)",
  },
  card: { width: "min(100%, 24rem)" },
  inner: { padding: "var(--space-4) var(--space-3)" },
  title: { fontSize: "var(--text-2xl)", marginBottom: "var(--space-1)" },
  sub: { color: "var(--text-2)", marginBottom: "var(--space-3)", fontSize: "var(--text-sm)" },
  form: { display: "flex", flexDirection: "column", gap: "var(--space-2)" },
  label: {
    display: "flex",
    flexDirection: "column",
    gap: "var(--space-1)",
    fontSize: "var(--text-sm)",
    fontWeight: 500,
  },
  input: {
    minHeight: 44,
    padding: "var(--space-1) var(--space-2)",
    border: "1px solid var(--border-strong)",
    borderRadius: "calc(var(--radius) / 2)",
    background: "var(--surface)",
    color: "var(--text)",
    fontSize: "var(--text-base)",
  },
  error: { fontSize: "var(--text-sm)", fontWeight: 500 },
  btn: {
    minHeight: 44,
    padding: "var(--space-1) var(--space-3)",
    background: "var(--accent)",
    color: "var(--on-accent)",
    border: "none",
    borderRadius: "calc(var(--radius) / 2)",
    fontWeight: 600,
    fontSize: "var(--text-base)",
    cursor: "pointer",
  },
};
