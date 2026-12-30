"""T13: field-doctor. No real network and no Docker: `doctor._http` is a fake."""

import json
import sys
import urllib.error
from datetime import UTC, datetime, timedelta

import pytest

from docmind.core.chat import UNIFORM_REFUSAL_TEXT
from field import doctor

CHECK_NAMES = [
    "keycloak_oidc",
    "chromadb",
    "model_host",
    "ingest_age",
    "acl_smoke_deny",
    "disk_free",
]
CLIENT_SECRET = "client-secret-SENTINEL"
PROBE_PASSWORD = "probe-password-SENTINEL"
TOKEN = "access-token-SENTINEL"
REFUSAL = {
    "answer": UNIFORM_REFUSAL_TEXT,
    "sources": [],
    "citations": [],
    "chunks_used": 0,
    "refused": True,
    "model": "none",
}


class FakeNet:
    """Stands in for `doctor._http`. `down` holds URL parts that refuse."""

    def __init__(self):
        self.calls = []
        self.down = set()
        self.ask_reply = dict(REFUSAL)

    def __call__(self, method, url, *, timeout, headers=None, body=None):
        self.calls.append((method, url, headers or {}, body))
        if any(part in url for part in self.down):
            raise urllib.error.URLError("Connection refused")
        if url.endswith("/.well-known/openid-configuration"):
            # The public names that the doctor must never call.
            reply = {
                "issuer": "https://public.example.test/auth/realms/harbor-ridge",
                "jwks_uri": "https://public.example.test/auth/certs",
            }
        elif url.endswith("/protocol/openid-connect/certs"):
            reply = {"keys": [{"kid": "k1"}, {"kid": "k2"}]}
        elif url.endswith("/protocol/openid-connect/token"):
            reply = {"access_token": TOKEN}
        elif url.endswith("/api/v2/heartbeat"):
            reply = {"nanosecond heartbeat": 1}
        elif url.endswith("/collections/docmind"):
            reply = {"id": "c-1", "metadata": {}}
        elif url.endswith("/collections/c-1/count"):
            reply = 257
        elif url.endswith("/api/tags"):
            reply = {"models": [{"name": "qwen3:14b", "model": "qwen3:14b"}]}
        elif url.endswith("/api/ask"):
            reply = self.ask_reply
        else:
            raise AssertionError(f"unexpected URL {url}")
        return 200, json.dumps(reply).encode()


def _write_report(path, age_days: float) -> None:
    ran_at = datetime.now(UTC) - timedelta(days=age_days)
    run_id = ran_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    path.write_text(json.dumps({"run_id": run_id}), encoding="utf-8")


@pytest.fixture
def report_path(tmp_path, monkeypatch):
    path = tmp_path / "ingest-report.json"
    _write_report(path, age_days=1)
    monkeypatch.setenv("DOCMIND_INGEST_REPORT_PATH", str(path))
    monkeypatch.setenv("DOCMIND_OLLAMA_BASE_URL", "http://model.test:11434")
    monkeypatch.setenv("DOCMIND_OLLAMA_MODEL", "qwen3:14b")
    monkeypatch.setenv("DOCMIND_MODEL_BACKEND", "ollama")
    monkeypatch.setenv("DOCMIND_DOCTOR_CLIENT_SECRET", CLIENT_SECRET)
    monkeypatch.setenv("DOCMIND_DOCTOR_PROBE_PASSWORD", PROBE_PASSWORD)
    for name in (
        "DOCMIND_DOCTOR_TOKEN_URL",
        "DOCMIND_DOCTOR_CLIENT_ID",
        "DOCMIND_DOCTOR_PROBE_USER",
        "DOCMIND_DOCTOR_PROBE_QUESTION",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    return path


@pytest.fixture
def net(monkeypatch, report_path):
    fake = FakeNet()
    monkeypatch.setattr(doctor, "_http", fake)
    return fake


def _by_name(report: dict) -> dict:
    return {check["name"]: check for check in report["checks"]}


def _lines(text: str) -> dict:
    """Map each check name in the plain output to its status word."""
    lines = [line.split() for line in text.splitlines() if line[:4] in ("PASS", "FAIL")]
    return {words[1]: words[0] for words in lines}


def test_doctor_all_checks_pass_exits_0_and_valid_json(net, capsys):
    code = doctor.main(["--json"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report["status"] == "ok"
    assert datetime.strptime(report["checked_at"], "%Y-%m-%dT%H:%M:%SZ")
    assert [check["name"] for check in report["checks"]] == CHECK_NAMES
    for check in report["checks"]:
        assert set(check) == {"name", "ok", "detail", "ms"}
        assert check["ok"] is True, check
        assert isinstance(check["ms"], int)


def test_doctor_keycloak_down_prints_fail_and_exits_1(net, capsys):
    net.down.add("keycloak:8080")
    code = doctor.main([])
    status = _lines(capsys.readouterr().out)
    assert code == 1
    assert status["keycloak_oidc"] == "FAIL"
    # Chroma, the model host and the ingest report do not need Keycloak.
    assert status["chromadb"] == status["model_host"] == status["ingest_age"] == "PASS"


def test_doctor_chroma_down_prints_fail_and_exits_1(net, capsys):
    net.down.add("chromadb:8000")
    code = doctor.main([])
    status = _lines(capsys.readouterr().out)
    assert code == 1
    assert status["chromadb"] == "FAIL"
    assert status["keycloak_oidc"] == status["model_host"] == "PASS"


def test_doctor_ollama_down_prints_fail_and_exits_1(net, capsys):
    net.down.add("model.test:11434")
    code = doctor.main([])
    out = capsys.readouterr().out
    status = _lines(out)
    assert code == 1
    assert status["model_host"] == "FAIL"
    assert "URLError" in out
    assert status["keycloak_oidc"] == status["chromadb"] == "PASS"


def test_doctor_acl_smoke_fails_if_refusal_not_uniform(net, capsys):
    leak = "The elevator bid is $48,000 [elevator_bid_2026.pdf, p.1]."
    bad_replies = [
        {**REFUSAL, "answer": leak},
        {**REFUSAL, "citations": [{"page_number": 1}]},
        {**REFUSAL, "sources": [{"page_number": 1}]},
        {**REFUSAL, "chunks_used": 3},
        {**REFUSAL, "refused": False},
    ]
    for reply in bad_replies:
        net.ask_reply = reply
        code = doctor.main(["--json"])
        out = capsys.readouterr().out
        check = _by_name(json.loads(out))["acl_smoke_deny"]
        assert code == 1
        assert check["ok"] is False
        # The doctor never prints what the model said.
        assert "48,000" not in out


def test_doctor_stale_ingest_and_low_disk_fail(net, report_path, capsys):
    _write_report(report_path, age_days=45)
    code = doctor.main(["--json", "--min-disk-free-gb", "1000000000"])
    report = json.loads(capsys.readouterr().out)
    checks = _by_name(report)
    assert code == 1
    assert report["status"] == "fail"
    assert checks["ingest_age"]["ok"] is False
    assert "45.0 days" in checks["ingest_age"]["detail"]
    assert checks["disk_free"]["ok"] is False
    assert [name for name, c in checks.items() if not c["ok"]] == [
        "ingest_age",
        "disk_free",
    ]


def test_doctor_keycloak_check_never_follows_discovery_urls(net, capsys):
    doctor.main(["--json"])
    urls = [url for _, url, _, _ in net.calls]
    base = "http://keycloak:8080/auth/realms/harbor-ridge"
    assert f"{base}/.well-known/openid-configuration" in urls
    assert f"{base}/protocol/openid-connect/certs" in urls
    assert not any("public.example.test" in url for url in urls)

    # --keycloak-url moves the token request too (review round 2).
    net.calls.clear()
    other = "http://kc-alt:8080/auth/realms/harbor-ridge"
    assert doctor.main(["--json", "--keycloak-url", other]) == 0
    urls = [url for _, url, _, _ in net.calls]
    assert f"{other}/protocol/openid-connect/token" in urls
    assert not any("keycloak:8080" in url for url in urls)


def test_doctor_never_writes_a_token_secret_or_password(net, monkeypatch, capsys):
    secrets = (CLIENT_SECRET, PROBE_PASSWORD, TOKEN)
    for argv in ([], ["--json"]):
        doctor.main(argv)
        seen = capsys.readouterr()
        assert not any(s in seen.out + seen.err for s in secrets)
    # The probe did use the token and the secrets, so the asserts above bite.
    ask = [call for call in net.calls if call[1].endswith("/api/ask")]
    assert ask[0][2]["Authorization"] == f"Bearer {TOKEN}"
    form = [call for call in net.calls if call[1].endswith("/token")][0][3].decode()
    assert CLIENT_SECRET in form
    assert PROBE_PASSWORD in form

    # An error text that holds a secret is masked.
    def leaky(method, url, **kwargs):
        if url.endswith("/api/ask"):
            raise RuntimeError(f"boom {CLIENT_SECRET} {PROBE_PASSWORD}")
        return net(method, url, **kwargs)

    monkeypatch.setattr(doctor, "_http", leaky)
    for argv in ([], ["--json"]):
        assert doctor.main(argv) == 1
        seen = capsys.readouterr()
        assert not any(s in seen.out + seen.err for s in secrets)
        assert "RuntimeError: boom *** ***" in seen.out


def test_doctor_missing_secret_names_the_variable(net, monkeypatch, capsys):
    monkeypatch.delenv("DOCMIND_DOCTOR_CLIENT_SECRET")
    code = doctor.main(["--json"])
    out = capsys.readouterr().out
    check = _by_name(json.loads(out))["acl_smoke_deny"]
    assert code == 1
    assert check["ok"] is False
    assert "DOCMIND_DOCTOR_CLIENT_SECRET" in check["detail"]
    assert "DOCMIND_DOCTOR_PROBE_PASSWORD" not in check["detail"]
    assert PROBE_PASSWORD not in out


def test_doctor_no_color_means_no_ansi_codes(net, monkeypatch, capsys):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    doctor.main([])
    assert "\x1b" not in capsys.readouterr().out
    monkeypatch.delenv("NO_COLOR")
    doctor.main([])
    assert "\x1b[32mPASS" in capsys.readouterr().out
