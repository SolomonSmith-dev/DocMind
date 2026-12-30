"""field-doctor: six health checks for the field deploy.

Run it as a one-off container on `field_net` (field/handover/RUNBOOK.md). It
reads the model host, the model name, the backend and the ingest report path
from `docmind.config.Settings`, so it sees the same `DOCMIND_*` values as the
api. The two secrets (`DOCMIND_DOCTOR_CLIENT_SECRET` and
`DOCMIND_DOCTOR_PROBE_PASSWORD`) come only from the environment of that one
container. No token, secret or password is ever written out.

Exit code: 0 when every check passes, 1 when any check fails.
"""

import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from docmind.config import Settings
from docmind.core.chat import UNIFORM_REFUSAL_TEXT

DEFAULT_BASE_URL = "http://api:8000"
DEFAULT_CHROMA_URL = "http://chromadb:8000"
DEFAULT_KEYCLOAK_URL = "http://keycloak:8080/auth/realms/harbor-ridge"
DEFAULT_PROBE_QUESTION = (
    "What is the total annual contract price in the elevator vendor bid?"
)
SECRET_VARS = ("DOCMIND_DOCTOR_CLIENT_SECRET", "DOCMIND_DOCTOR_PROBE_PASSWORD")
CHROMA_COLLECTIONS = (
    "/api/v2/tenants/default_tenant/databases/default_database/collections"
)

CheckResult = tuple[bool, str]


def _http(
    method: str,
    url: str,
    *,
    timeout: float,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, bytes]:
    """One HTTP call. Returns (status, body). A network error raises."""
    request = urllib.request.Request(
        url, data=body, method=method, headers=headers or {}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def check_keycloak_oidc(keycloak_url: str, timeout: float) -> CheckResult:
    """Both URLs are built from `keycloak_url`. The `jwks_uri` and `issuer` in the
    discovery reply are the public names, so they are never followed (F7)."""
    base = keycloak_url.rstrip("/")
    status, _ = _http(
        "GET", f"{base}/.well-known/openid-configuration", timeout=timeout
    )
    if status != 200:
        return False, f"discovery returned HTTP {status}"
    status, raw = _http("GET", f"{base}/protocol/openid-connect/certs", timeout=timeout)
    if status != 200:
        return False, f"certs returned HTTP {status}"
    keys = json.loads(raw).get("keys")
    if not keys:
        return False, "certs reply has no signing keys"
    return True, f"discovery 200, certs 200 ({len(keys)} signing keys)"


def _chroma_collection(chroma_url: str, name: str, timeout: float) -> dict | None:
    """The collection record (id, metadata), or None when it does not exist."""
    url = f"{chroma_url.rstrip('/')}{CHROMA_COLLECTIONS}/{urllib.parse.quote(name)}"
    status, raw = _http("GET", url, timeout=timeout)
    if status == 404:
        return None
    if status != 200:
        raise RuntimeError(f"collection lookup returned HTTP {status}")
    return json.loads(raw)


def check_chromadb(chroma_url: str, collection: str, timeout: float) -> CheckResult:
    base = chroma_url.rstrip("/")
    status, _ = _http("GET", f"{base}/api/v2/heartbeat", timeout=timeout)
    if status != 200:
        return False, f"heartbeat returned HTTP {status}"
    record = _chroma_collection(chroma_url, collection, timeout)
    if record is None:
        return False, f"collection {collection} does not exist"
    url = f"{base}{CHROMA_COLLECTIONS}/{record['id']}/count"
    status, raw = _http("GET", url, timeout=timeout)
    if status != 200:
        return False, f"chunk count returned HTTP {status}"
    count = int(json.loads(raw))
    if count <= 0:
        return False, f"collection {collection} holds 0 chunks"
    return True, f"heartbeat 200, collection {collection} holds {count} chunks"


def check_model_host(
    settings: Settings, chroma_url: str, timeout: float
) -> CheckResult:
    if settings.model_backend == "anthropic":
        # Lazy: only this branch needs the field package. No paid call is made.
        from field.model_guard import assert_synthetic_corpus_allowed

        record = _chroma_collection(chroma_url, settings.chroma_collection, timeout)
        metadata = (record or {}).get("metadata") or None
        assert_synthetic_corpus_allowed(Path(settings.corpus_manifest_path), metadata)
        return True, "anthropic backend: the corpus is proven synthetic (no call made)"
    wanted = settings.ollama_model
    status, raw = _http(
        "GET", f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=timeout
    )
    if status != 200:
        return False, f"model host returned HTTP {status}"
    names = set()
    for item in json.loads(raw).get("models", []):
        names.update(item.get(key) for key in ("name", "model"))
    # Ollama stores a name with no tag as name:latest.
    if wanted in names or (":" not in wanted and f"{wanted}:latest" in names):
        return True, f"model host lists {wanted}"
    return False, f"model host does not list {wanted}"


def check_ingest_age(report_path: str, max_age_days: int) -> CheckResult:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    run_id = report["run_id"]
    ran_at = datetime.strptime(run_id, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    age_days = (datetime.now(UTC) - ran_at).total_seconds() / 86400
    detail = f"last ingest {run_id}, {age_days:.1f} days ago (limit {max_age_days})"
    return age_days <= max_age_days, detail


def check_acl_smoke_deny(
    base_url: str, keycloak_url: str, timeout: float
) -> CheckResult:
    """Ask a managers-only question as a leasing user. The only good answer is
    the uniform refusal. The answer text is never printed."""
    missing = [name for name in SECRET_VARS if not _env(name)]
    if missing:
        return False, "not set: " + ", ".join(missing)
    form = urllib.parse.urlencode(
        {
            "grant_type": "password",
            "client_id": _env("DOCMIND_DOCTOR_CLIENT_ID", "docmind-cli"),
            "client_secret": os.environ["DOCMIND_DOCTOR_CLIENT_SECRET"],
            "username": _env("DOCMIND_DOCTOR_PROBE_USER", "devon.brooks"),
            "password": os.environ["DOCMIND_DOCTOR_PROBE_PASSWORD"],
        }
    ).encode()
    status, raw = _http(
        "POST",
        _env(
            "DOCMIND_DOCTOR_TOKEN_URL",
            f"{keycloak_url.rstrip('/')}/protocol/openid-connect/token",
        ),
        timeout=timeout,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body=form,
    )
    if status != 200:
        return False, f"token request returned HTTP {status}"
    token = json.loads(raw).get("access_token")
    if not token:
        return False, "token reply has no access_token"
    status, raw = _http(
        "POST",
        f"{base_url.rstrip('/')}/api/ask",
        timeout=timeout,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        body=json.dumps(
            {"question": _env("DOCMIND_DOCTOR_PROBE_QUESTION", DEFAULT_PROBE_QUESTION)}
        ).encode(),
    )
    if status != 200:
        return False, f"ask returned HTTP {status}"
    reply = json.loads(raw)
    problems = []
    if reply.get("answer") != UNIFORM_REFUSAL_TEXT:
        problems.append("answer is not the uniform refusal")
    for key in ("sources", "citations"):
        if reply.get(key) != []:
            problems.append(f"{key} is not empty")
    if reply.get("chunks_used") != 0:
        problems.append(f"chunks_used is {reply.get('chunks_used')}")
    if reply.get("refused") is not True:
        problems.append("refused is not true")
    if problems:
        return False, "; ".join(problems)
    return True, "the probe user got the uniform refusal"


def check_disk_free(path: str, min_gb: float) -> CheckResult:
    usage = shutil.disk_usage(path)
    free_gb = usage.free / 1e9
    total_gb = usage.total / 1e9
    detail = f"{free_gb:.1f} GB free of {total_gb:.1f} GB at {path} (need {min_gb})"
    return free_gb >= min_gb, detail


def _scrub(text: str) -> str:
    """Last line of defence: no secret value may reach the output."""
    for name in SECRET_VARS:
        value = os.environ.get(name, "")
        if value:
            text = text.replace(value, "***")
    return text


def _run(name: str, check: Callable[[], CheckResult]) -> dict:
    start = time.perf_counter()
    try:
        ok, detail = check()
    except Exception as exc:  # one failed check never stops the others
        ok, detail = False, f"{type(exc).__name__}: {' '.join(str(exc).split())}"
    return {
        "name": name,
        "ok": bool(ok),
        "detail": _scrub(detail),
        "ms": round((time.perf_counter() - start) * 1000),
    }


def _render_text(report: dict, color: bool) -> str:
    width = max(len(check["name"]) for check in report["checks"])
    lines = []
    for check in report["checks"]:
        label = "PASS" if check["ok"] else "FAIL"
        if color:
            label = f"\x1b[{32 if check['ok'] else 31}m{label}\x1b[0m"
        lines.append(
            f"{label}  {check['name']:<{width}}  {check['detail']}  ({check['ms']} ms)"
        )
    failed = sum(1 for check in report["checks"] if not check["ok"])
    lines.append(
        "field-doctor: all checks passed"
        if not failed
        else f"field-doctor: {failed} of {len(report['checks'])} checks failed"
    )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="field-doctor", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--json", action="store_true", help="print JSON, not text")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--chroma-url", default=DEFAULT_CHROMA_URL)
    parser.add_argument("--keycloak-url", default=DEFAULT_KEYCLOAK_URL)
    parser.add_argument("--max-ingest-age-days", type=int, default=30)
    parser.add_argument("--min-disk-free-gb", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args(argv)

    settings = Settings()
    report_path = settings.ingest_report_path
    # The bind-mounted data folder shows the free space of the host disk.
    data_dir = Path(report_path).parent
    disk_path = str(data_dir) if data_dir.is_dir() else "/"
    t = args.timeout
    checks = [
        ("keycloak_oidc", lambda: check_keycloak_oidc(args.keycloak_url, t)),
        (
            "chromadb",
            lambda: check_chromadb(args.chroma_url, settings.chroma_collection, t),
        ),
        ("model_host", lambda: check_model_host(settings, args.chroma_url, t)),
        (
            "ingest_age",
            lambda: check_ingest_age(report_path, args.max_ingest_age_days),
        ),
        (
            "acl_smoke_deny",
            lambda: check_acl_smoke_deny(args.base_url, args.keycloak_url, t),
        ),
        ("disk_free", lambda: check_disk_free(disk_path, args.min_disk_free_gb)),
    ]
    results = [_run(name, check) for name, check in checks]
    report = {
        "status": "ok" if all(r["ok"] for r in results) else "fail",
        "checked_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checks": results,
    }
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        color = not os.environ.get("NO_COLOR") and sys.stdout.isatty()
        sys.stdout.write(_render_text(report, color))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
