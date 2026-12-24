const BASE = "";

export interface AuthConfig {
  field_mode: boolean;
  oidc_authority: string;
  oidc_client_id: string;
  oidc_redirect_path: string;
}

export interface Principal {
  sub: string;
  username: string;
  role: string;
  groups: string[];
  auth_mode: string;
}

let fieldMode = false;
// Field mode keeps the OIDC access token in module memory only, never in web storage.
let accessToken: string | null = null;
let onUnauthorized: (() => void) | null = null;

export function setFieldMode(enabled: boolean): void {
  fieldMode = enabled;
}

export function setAccessToken(token: string | null): void {
  accessToken = token;
}

export function setOnUnauthorized(cb: (() => void) | null): void {
  onUnauthorized = cb;
}

function getToken(): string | null {
  return fieldMode ? accessToken : sessionStorage.getItem("docmind_token");
}

function authHeaders(): Record<string, string> {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function authFetch(
  url: string,
  init: RequestInit & { headers?: Record<string, string> } = {},
): Promise<Response> {
  const res = await fetch(url, { ...init, headers: { ...authHeaders(), ...init.headers } });
  if (fieldMode && res.status === 401) {
    accessToken = null;
    onUnauthorized?.();
  }
  return res;
}

export async function fetchAuthConfig(): Promise<AuthConfig> {
  const res = await fetch(`${BASE}/api/auth/config`);
  if (!res.ok) throw new Error(`Auth config failed (${res.status})`);
  return res.json();
}

export async function fetchMe(): Promise<Principal> {
  const res = await authFetch(`${BASE}/api/me`);
  if (!res.ok) throw new Error(`Failed to load user (${res.status})`);
  return res.json();
}

export async function login(username: string, password: string): Promise<string> {
  const res = await fetch(`${BASE}/api/auth/token`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) throw new Error("Invalid credentials");
  const data = await res.json();
  sessionStorage.setItem("docmind_token", data.access_token);
  return data.access_token;
}

export function logout(): void {
  sessionStorage.removeItem("docmind_token");
  accessToken = null;
}

export interface DocumentInfo {
  document_id: string;
  filename: string;
  pages: number;
  chunks: number;
  uploaded_at: string;
}

export interface UploadResult {
  document_id: string;
  filename: string;
  pages: number;
  chunks: number;
  status: string;
}

export async function uploadDocument(file: File): Promise<UploadResult> {
  const form = new FormData();
  form.append("file", file);
  const res = await authFetch(`${BASE}/api/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail ?? `Upload failed (${res.status})`);
  }
  return res.json();
}

export async function listDocuments(): Promise<DocumentInfo[]> {
  const res = await authFetch(`${BASE}/api/documents`);
  if (!res.ok) throw new Error("Failed to load documents");
  return res.json();
}

// A chunk the search returned: the evidence the model was given.
export interface Source {
  page_number: number;
  source_filename: string;
  text_snippet: string;
  page_label?: string | null;
}

// A page the answer text names. The file name is "" when no Source has that page.
export interface CitedPage {
  page_number: number;
  source_filename: string;
}

export interface AskResult {
  answer: string;
  sources: Source[];
  citations: CitedPage[];
  model: string;
  chunks_used: number;
  confidence: number;
  low_confidence: boolean;
  session_id: string | null;
  refused?: boolean;
}

// HTTP 401, 403 and 503 are failures of the system, not of the question: they start with "FAIL: ".
async function failure(res: Response, fallback: string): Promise<Error> {
  const err = await res.json().catch(() => ({}));
  // A 422 carries a list in `detail`, which would show as "[object Object]".
  const message = typeof err.detail === "string" ? err.detail : `${fallback} (${res.status})`;
  return new Error([401, 403, 503].includes(res.status) ? `FAIL: ${message}` : message);
}

// The one place that decides where kola ink may go: an error that starts with "FAIL:".
export function errorColor(message: string): string {
  return message.startsWith("FAIL:") ? "var(--pigment-kola)" : "var(--text)";
}

export async function askQuestion(
  question: string,
  sessionId: string | null,
): Promise<AskResult> {
  const res = await authFetch(`${BASE}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, session_id: sessionId }),
  });
  if (!res.ok) throw await failure(res, "Request failed");
  return res.json();
}

export interface FormatCounts {
  found: number;
  parsed: number;
  ocr: number;
  deduped: number;
  superseded: number;
  failed: number;
}

export interface IngestReportData {
  run_id: string;
  totals: {
    found: number;
    parsed: number;
    ocr_applied: number;
    deduped_skipped: number;
    superseded_flagged: number;
    failed: number;
  };
  by_format: Record<string, FormatCounts>;
  acl_conflicts: { paths: string[]; resolved_groups: string[] }[];
  failures: { rel_path: string; format: string; reason_code: string; detail: string }[];
}

export async function fetchIngestReport(): Promise<IngestReportData> {
  const res = await authFetch(`${BASE}/api/field/ingest-report`);
  if (res.status === 404) throw new Error("No ingest report found. Run field-ingest.");
  if (!res.ok) throw await failure(res, "Report request failed");
  return res.json();
}
