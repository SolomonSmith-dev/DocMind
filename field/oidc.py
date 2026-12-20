"""Field-mode Keycloak token verification (RS256 only, keys from JWKS)."""

import threading
from time import monotonic

import jwt
import structlog
from fastapi import HTTPException, status
from jwt import PyJWKClient
from jwt.exceptions import PyJWKClientConnectionError, PyJWTError

from docmind.config import Settings
from docmind.core.auth import Principal

logger = structlog.get_logger()

ALGORITHM = "RS256"
# Highest first: the first mapped group is the role shown on screen.
ROLE_PRECEDENCE = ("managers", "leasing", "maintenance")
REFRESH_COOLDOWN_SECONDS = 10.0

_clients: dict[str, PyJWKClient] = {}
_last_forced_refresh: dict[str, float] = {}
_lock = threading.Lock()


def reset_jwks_cache() -> None:
    """Drop cached JWKS clients and refresh cooldowns (tests only)."""
    with _lock:
        _clients.clear()
        _last_forced_refresh.clear()


def _unauthorized(reason: str, **fields: object) -> HTTPException:
    logger.warning("oidc_token_rejected", reason=reason, **fields)
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _client(url: str) -> PyJWKClient:
    with _lock:
        if url not in _clients:
            _clients[url] = PyJWKClient(url, timeout=5)
        return _clients[url]


def _signing_key(url: str, kid: str) -> jwt.PyJWK:
    client = _client(url)
    key = client.match_kid(client.get_signing_keys(), kid)
    if key is not None:
        return key
    # Unknown kid: Keycloak may have rotated. Allow one forced refresh per
    # cooldown window so random-kid tokens cannot flood Keycloak.
    with _lock:
        now = monotonic()
        last = _last_forced_refresh.get(url)
        if last is not None and now - last < REFRESH_COOLDOWN_SECONDS:
            raise _unauthorized("unknown_kid_cooldown", kid=kid)
        _last_forced_refresh[url] = now
    key = client.match_kid(client.get_signing_keys(refresh=True), kid)
    if key is None:
        raise _unauthorized("unknown_kid", kid=kid)
    return key


def verify_oidc_token(token: str, settings: Settings) -> Principal:
    """Verify a Keycloak access token and map its groups to a Principal.

    401 for any token problem. 403 for a valid token with no known group.
    """
    try:
        header = jwt.get_unverified_header(token)
        # Check the header before any key lookup. The allowed list is fixed,
        # never taken from the token, so HS256 or "none" cannot get in.
        if header.get("alg") != ALGORITHM:
            raise _unauthorized("algorithm", alg=str(header.get("alg")))
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise _unauthorized("missing_kid")
        key = _signing_key(settings.oidc_jwks_url, kid)
        claims = jwt.decode(
            token,
            key.key,
            algorithms=[ALGORITHM],
            issuer=settings.oidc_issuer_url,
            audience=settings.oidc_audience,
            leeway=settings.oidc_clock_skew_seconds,
            options={"require": ["exp", "sub", "iss", "aud"]},
        )
    except PyJWKClientConnectionError as exc:
        logger.warning("oidc_jwks_unavailable", error=str(exc))
        raise _unauthorized("jwks_unavailable") from exc
    except PyJWTError as exc:
        raise _unauthorized("invalid", error=str(exc)) from exc

    raw = claims.get(settings.oidc_groups_claim)
    if not isinstance(raw, list):
        raw = []
    names = {g.removeprefix("/") for g in raw if isinstance(g, str)}
    groups = tuple(g for g in ROLE_PRECEDENCE if g in names)
    if not groups:
        logger.warning("oidc_no_group", sub=claims["sub"])
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No authorized group mapped",
        )
    return Principal(
        sub=claims["sub"],
        username=claims.get("preferred_username") or claims["sub"],
        role=groups[0],
        groups=groups,
        auth_mode="oidc",
    )
