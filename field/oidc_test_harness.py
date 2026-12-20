"""Local stand-in for Keycloak: RSA keys, RS256 tokens and a patched JWKS.

Plain Python (not a pytest fixture) so tests and `run.py --mode field` can
share it. It never opens a network connection.
"""

import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any
from unittest import mock

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt import PyJWKClient
from jwt.algorithms import RSAAlgorithm
from jwt.exceptions import PyJWKClientConnectionError

from field.oidc import reset_jwks_cache

# Synthetic Harbor Ridge accounts, one per group (field/customer/roles.md).
USERS = {
    "managers": "maya.chen",
    "leasing": "devon.brooks",
    "maintenance": "carlos.vega",
}

ISSUER = "https://docmind.test/auth/realms/harbor-ridge"
JWKS_URL = (
    "http://keycloak.test:8080/auth/realms/harbor-ridge/protocol/openid-connect/certs"
)
AUDIENCE = "docmind-api"


class LocalOidcHarness:
    def __init__(
        self, issuer: str = ISSUER, jwks_url: str = JWKS_URL, audience: str = AUDIENCE
    ) -> None:
        self.issuer = issuer
        self.jwks_url = jwks_url
        self.audience = audience
        self.jwks_fetches = 0
        self._keys: dict[str, rsa.RSAPrivateKey] = {}
        self.kid = self.rotate_key()

    def rotate_key(self) -> str:
        """Add a new signing key, make it current and return its kid.

        Old keys stay published, as in a Keycloak rotation.
        """
        kid = f"test-{uuid.uuid4().hex[:12]}"
        self._keys[kid] = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.kid = kid
        return kid

    def jwks(self) -> dict[str, Any]:
        keys = []
        for kid, private_key in self._keys.items():
            jwk = RSAAlgorithm.to_jwk(private_key.public_key(), as_dict=True)
            keys.append({**jwk, "kid": kid, "use": "sig", "alg": "RS256"})
        return {"keys": keys}

    def env(self) -> dict[str, str]:
        """DOCMIND_ variables that point a field-mode app at this harness."""
        return {
            "DOCMIND_FIELD_MODE": "true",
            "DOCMIND_OIDC_ISSUER_URL": self.issuer,
            "DOCMIND_OIDC_JWKS_URL": self.jwks_url,
            "DOCMIND_OIDC_AUDIENCE": self.audience,
        }

    def mint_token(
        self,
        role: str,
        *,
        sub: str | None = None,
        groups: Sequence[str] | None = None,
        exp_offset_seconds: int = 300,
        kid: str | None = None,
    ) -> str:
        """An RS256 access token shaped like Keycloak's.

        A `kid` the harness does not hold is put in the header as is and the
        token is signed with the current key, to test unknown or forged kids.
        """
        kid = kid or self.kid
        username = USERS.get(role, role)
        now = int(time.time())
        claims = {
            "iss": self.issuer,
            "aud": self.audience,
            "sub": sub or f"sub-{username}",
            "preferred_username": username,
            "azp": "docmind-web",
            "groups": [role] if groups is None else list(groups),
            "iat": now,
            "exp": now + exp_offset_seconds,
        }
        signer = self._keys.get(kid, self._keys[self.kid])
        return jwt.encode(claims, signer, algorithm="RS256", headers={"kid": kid})

    @contextmanager
    def patched_jwks(self) -> Iterator[None]:
        """Serve this harness's JWKS to every PyJWKClient; no network."""
        harness = self

        def fake_fetch(client: PyJWKClient) -> dict[str, Any]:
            if client.uri != harness.jwks_url:
                raise PyJWKClientConnectionError(f"unreachable in tests: {client.uri}")
            harness.jwks_fetches += 1
            data = harness.jwks()
            if client.jwk_set_cache is not None:
                client.jwk_set_cache.put(data)
            return data

        reset_jwks_cache()
        try:
            with mock.patch.object(PyJWKClient, "fetch_data", fake_fetch):
                yield
        finally:
            reset_jwks_cache()
