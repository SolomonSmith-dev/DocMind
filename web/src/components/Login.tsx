import { FormEvent, useState } from "react";
import { AuthConfig, login } from "../api";
import { startLogin } from "../oidc";

interface Props {
  authConfig: AuthConfig | null;
  startupError: boolean;
  onLogin: () => void;
}

export default function Login({ authConfig, startupError, onLogin }: Props) {
  const [username, setUsername] = useState("demo");
  const [password, setPassword] = useState("demo1234");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  if (startupError || !authConfig) {
    return (
      <div style={styles.wrapper}>
        <div style={styles.card}>
          <h1 style={styles.title}>DocMind</h1>
          <p style={styles.error} role="alert">FAIL: Could not load auth configuration.</p>
        </div>
      </div>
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
      <div style={styles.wrapper}>
        <div style={styles.card}>
          <h1 style={styles.title}>DocMind</h1>
          <p style={styles.sub}>RAG-powered document Q&amp;A</p>
          <div style={styles.form}>
            {error && <p style={styles.error} role="alert">{error}</p>}
            <button style={styles.btn} type="button" onClick={handleSso} disabled={loading}>
              {loading ? "Redirecting..." : "Sign in with Harbor Ridge SSO"}
            </button>
          </div>
        </div>
      </div>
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
    <div style={styles.wrapper}>
      <div style={styles.card}>
        <h1 style={styles.title}>DocMind</h1>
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
          {error && <p style={styles.error}>{error}</p>}
          <button style={styles.btn} type="submit" disabled={loading}>
            {loading ? "Signing in..." : "Sign in"}
          </button>
        </form>
      </div>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  wrapper: {
    minHeight: "100vh",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    background: "#f8fafc",
  },
  card: {
    background: "#fff",
    borderRadius: 12,
    padding: "2.5rem 2rem",
    boxShadow: "0 4px 24px rgba(0,0,0,0.08)",
    width: 360,
  },
  title: { fontSize: 28, fontWeight: 700, marginBottom: 4 },
  sub: { color: "#64748b", marginBottom: "1.5rem", fontSize: 14 },
  form: { display: "flex", flexDirection: "column", gap: 14 },
  label: { display: "flex", flexDirection: "column", gap: 4, fontSize: 14, fontWeight: 500 },
  input: {
    padding: "8px 10px",
    border: "1px solid #cbd5e1",
    borderRadius: 6,
    fontSize: 14,
    outline: "none",
  },
  error: { color: "#ef4444", fontSize: 13 },
  btn: {
    marginTop: 4,
    padding: "10px 0",
    background: "#2563eb",
    color: "#fff",
    border: "none",
    borderRadius: 6,
    fontWeight: 600,
    fontSize: 15,
    cursor: "pointer",
  },
};
