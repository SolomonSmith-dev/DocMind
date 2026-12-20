"""T7a: field-mode OIDC auth (Keycloak RS256) and the non-field fallback."""

# The fixtures are imported (T8 registers them in conftest.py), so their use
# as test parameters reads as a redefinition to pyflakes.
# ruff: noqa: F811

import base64
import hashlib
import hmac
import json

import jwt
import pytest
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient

from docmind.app import create_app
from docmind.config import DEFAULT_JWT_SECRET
from docmind.core.auth import create_access_token
from field.oidc_test_harness import USERS, LocalOidcHarness
from field.tests._oidc_fixtures import (  # noqa: F401
    field_test_client,
    mock_jwks_server,
    prepare_test_app,
    rsa_oidc_keypair,
)


def _me(client: TestClient, token: str):
    return client.get("/api/me", headers={"Authorization": f"Bearer {token}"})


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _forge(header: dict, claims: dict, hmac_key: bytes | None) -> str:
    """Hand-built JWT, for algorithms PyJWT refuses to sign with."""
    signing_input = (
        f"{_b64(json.dumps(header).encode())}.{_b64(json.dumps(claims).encode())}"
    )
    sig = b""
    if hmac_key is not None:
        sig = hmac.new(hmac_key, signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{_b64(sig)}"


def test_valid_rs256_tokens_return_me_role_for_all_3_users(
    field_test_client, mock_jwks_server
):
    for role, username in USERS.items():
        resp = _me(field_test_client, mock_jwks_server.mint_token(role))
        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "sub": f"sub-{username}",
            "username": username,
            "role": role,
            "groups": [role],
            "auth_mode": "oidc",
        }
    # Leading "/" stripped, unknown groups dropped, precedence picks the role.
    token = mock_jwks_server.mint_token(
        "leasing", groups=["/maintenance", "admins", "/managers"]
    )
    body = _me(field_test_client, token).json()
    assert body["role"] == "managers"
    assert body["groups"] == ["managers", "maintenance"]


def test_expired_token_returns_401(field_test_client, mock_jwks_server):
    expired = mock_jwks_server.mint_token("managers", exp_offset_seconds=-120)
    assert _me(field_test_client, expired).status_code == 401
    # Inside the 30 s clock-skew leeway the token still passes.
    skewed = mock_jwks_server.mint_token("managers", exp_offset_seconds=-10)
    assert _me(field_test_client, skewed).status_code == 200


def test_wrong_audience_returns_401(field_test_client, mock_jwks_server):
    token = mock_jwks_server.mint_token("managers")
    field_test_client.app.state.settings.oidc_audience = "some-other-api"
    assert _me(field_test_client, token).status_code == 401


def test_wrong_issuer_returns_401(field_test_client, mock_jwks_server):
    token = mock_jwks_server.mint_token("managers")
    # The internal Keycloak URL is not the issuer the API trusts.
    field_test_client.app.state.settings.oidc_issuer_url = (
        "http://keycloak:8080/auth/realms/harbor-ridge"
    )
    assert _me(field_test_client, token).status_code == 401


def test_hs256_default_secret_token_returns_401(field_test_client, mock_jwks_server):
    harness = mock_jwks_server
    claims = jwt.decode(
        harness.mint_token("managers"), options={"verify_signature": False}
    )
    public_pem = jwt.PyJWK(harness.jwks()["keys"][0]).key.public_bytes(
        Encoding.PEM, PublicFormat.SubjectPublicKeyInfo
    )
    forged = {
        "local default secret": create_access_token(
            "maya.chen", DEFAULT_JWT_SECRET, "HS256", 60
        ),
        "HS256 default secret, OIDC claims": jwt.encode(
            claims, DEFAULT_JWT_SECRET, algorithm="HS256", headers={"kid": harness.kid}
        ),
        "HS256 keyed with RSA public key": _forge(
            {"alg": "HS256", "typ": "JWT", "kid": harness.kid}, claims, public_pem
        ),
        "alg none": _forge(
            {"alg": "none", "typ": "JWT", "kid": harness.kid}, claims, None
        ),
        "RS512 with trusted key": jwt.encode(
            claims,
            harness._keys[harness.kid],
            algorithm="RS512",
            headers={"kid": harness.kid},
        ),
        "RS256 from another key, trusted kid": LocalOidcHarness().mint_token(
            "managers", kid=harness.kid
        ),
        "garbage": "not-a-jwt",
    }
    for label, token in forged.items():
        assert _me(field_test_client, token).status_code == 401, label


def test_unmapped_or_empty_group_returns_403(field_test_client, mock_jwks_server):
    for groups in ([], ["admins"], ["/parent/managers", "Managers"]):
        token = mock_jwks_server.mint_token("managers", groups=groups)
        assert _me(field_test_client, token).status_code == 403, groups
    # Missing groups claim.
    field_test_client.app.state.settings.oidc_groups_claim = "roles"
    token = mock_jwks_server.mint_token("managers")
    assert _me(field_test_client, token).status_code == 403


def test_jwks_refreshes_on_unknown_kid_rotation(
    field_test_client, mock_jwks_server, monkeypatch
):
    harness = mock_jwks_server
    clock = [1000.0]
    monkeypatch.setattr("field.oidc.monotonic", lambda: clock[0])

    first = harness.mint_token("leasing")
    assert _me(field_test_client, first).status_code == 200
    assert harness.jwks_fetches == 1

    # Rotation right after cold start: one forced refresh finds the new key.
    harness.rotate_key()
    rotated = harness.mint_token("leasing")
    assert _me(field_test_client, rotated).status_code == 200
    assert harness.jwks_fetches == 2
    assert _me(field_test_client, rotated).status_code == 200
    assert _me(field_test_client, first).status_code == 200
    assert harness.jwks_fetches == 2

    # Unknown kid inside the 10 s cooldown: 401 with no fetch.
    unknown = harness.mint_token("leasing", kid="unknown-kid")
    assert _me(field_test_client, unknown).status_code == 401
    assert harness.jwks_fetches == 2

    # After the cooldown: exactly one more refresh, still unknown, still 401.
    clock[0] += 11
    assert _me(field_test_client, unknown).status_code == 401
    assert _me(field_test_client, unknown).status_code == 401
    assert harness.jwks_fetches == 3

    # Unreachable JWKS fails closed.
    field_test_client.app.state.settings.oidc_jwks_url = "http://down.test/certs"
    assert _me(field_test_client, rotated).status_code == 401


def test_field_mode_rejects_local_token_403_and_unmounts_upload_and_documents_404(
    field_test_client, mock_jwks_server
):
    client = field_test_client
    assert client.app.state.users == {}
    login = client.post(
        "/api/auth/token", json={"username": "admin", "password": "docmind-admin"}
    )
    assert login.status_code == 403

    oidc = {"Authorization": f"Bearer {mock_jwks_server.mint_token('managers')}"}
    files = {"file": ("a.txt", b"hello world " * 20, "text/plain")}
    assert client.post("/api/upload", files=files, headers=oidc).status_code == 404
    assert client.get("/api/documents", headers=oidc).status_code == 404

    settings = client.app.state.settings
    local = create_access_token(
        "admin", settings.jwt_secret_key, settings.jwt_algorithm, 60
    )
    assert _me(client, local).status_code == 401
    query = client.post(
        "/api/query",
        json={"question": "pet policy"},
        headers={"Authorization": f"Bearer {local}"},
    )
    assert query.status_code == 401

    assert client.get("/api/auth/config").json() == {
        "field_mode": True,
        "oidc_authority": mock_jwks_server.issuer,
        "oidc_client_id": "docmind-web",
        "oidc_redirect_path": "/oidc/callback",
    }


def test_field_mode_boots_without_local_passwords_and_fails_without_oidc_even_with_insecure_defaults(  # noqa: E501
    monkeypatch, rsa_oidc_keypair
):
    for name in (
        "DOCMIND_JWT_SECRET_KEY",
        "DOCMIND_ADMIN_PASSWORD",
        "DOCMIND_DEMO_PASSWORD",
    ):
        monkeypatch.delenv(name, raising=False)
    env = rsa_oidc_keypair.env()

    # Control: the same defaults refuse to boot outside field mode.
    monkeypatch.delenv("DOCMIND_ALLOW_INSECURE_DEFAULTS", raising=False)
    monkeypatch.setenv("DOCMIND_FIELD_MODE", "false")
    with pytest.raises(RuntimeError, match="default"):
        create_app()

    for insecure in (None, "true"):
        if insecure is None:
            monkeypatch.delenv("DOCMIND_ALLOW_INSECURE_DEFAULTS", raising=False)
        else:
            monkeypatch.setenv("DOCMIND_ALLOW_INSECURE_DEFAULTS", insecure)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        assert create_app().state.users == {}
        for name in (
            "DOCMIND_OIDC_ISSUER_URL",
            "DOCMIND_OIDC_JWKS_URL",
            "DOCMIND_OIDC_AUDIENCE",
        ):
            monkeypatch.setenv(name, "")
            with pytest.raises(RuntimeError, match=name):
                create_app()
            monkeypatch.setenv(name, env[name])


def test_non_field_mode_keeps_local_login_and_upload(monkeypatch, tmp_path):
    monkeypatch.delenv("DOCMIND_FIELD_MODE", raising=False)
    app = prepare_test_app(create_app(), tmp_path)
    with TestClient(app) as client:
        login = client.post(
            "/api/auth/token", json={"username": "admin", "password": "docmind-admin"}
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        assert _me(client, login.json()["access_token"]).json() == {
            "sub": "admin",
            "username": "admin",
            "role": "local",
            "groups": [],
            "auth_mode": "local",
        }
        text = b"Harbor Ridge test note.\n\nThe quick brown fox jumps over the dog.\n"
        files = {"file": ("note.txt", text, "text/plain")}
        up = client.post("/api/upload", files=files, headers=headers)
        assert up.status_code == 201, up.text
        docs = client.get("/api/documents", headers=headers).json()
        assert [d["document_id"] for d in docs] == [up.json()["document_id"]]
        assert client.get("/api/auth/config").json()["field_mode"] is False
