"""JWT authentication and user identity.

Provides:
- POST /api/auth/token: issue a JWT for a username/password pair
- get_current_principal(): FastAPI dependency that validates Bearer tokens
  (local HS256, or Keycloak RS256 via field.oidc in field mode)
- get_current_user_id(): wrapper returning only the subject

Users live in SQLite (docmind.users); `docmind create-user` adds one.

Token format: HS256 JWT with {"sub": username, "exp": expiry}.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
import structlog
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt.exceptions import InvalidTokenError

logger = structlog.get_logger()

_bearer = HTTPBearer()


def create_access_token(
    subject: str,
    secret_key: str,
    algorithm: str,
    expire_minutes: int,
) -> str:
    """Issue a signed JWT that expires in `expire_minutes` minutes."""
    expires_at = datetime.now(UTC) + timedelta(minutes=expire_minutes)
    payload = {"sub": subject, "exp": expires_at}
    return jwt.encode(payload, secret_key, algorithm=algorithm)


def decode_token(token: str, secret_key: str, algorithm: str) -> str:
    """Validate a JWT and return the subject (username).

    Raises HTTPException 401 on any validation failure.
    """
    try:
        payload = jwt.decode(token, secret_key, algorithms=[algorithm])
        subject: str | None = payload.get("sub")
        if subject is None:
            raise InvalidTokenError("missing sub claim")
        return subject
    except InvalidTokenError as exc:
        logger.warning("jwt_validation_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


@dataclass(frozen=True)
class Principal:
    sub: str
    username: str
    role: str  # "managers" | "leasing" | "maintenance" | "local"
    groups: tuple[str, ...]
    auth_mode: str  # "oidc" | "local"


def get_current_principal(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(_bearer)],
) -> Principal:
    """FastAPI dependency: validate the Bearer token and return its Principal.

    A sync def on purpose: FastAPI runs it in the threadpool, so a blocking
    JWKS fetch in field mode never stalls the event loop.
    """
    settings = request.app.state.settings
    if settings.field_mode:
        # Lazy import: non-field installs never load the field package.
        from field.oidc import verify_oidc_token

        return verify_oidc_token(credentials.credentials, settings)
    sub = decode_token(
        credentials.credentials,
        settings.jwt_secret_key,
        settings.jwt_algorithm,
    )
    return Principal(sub=sub, username=sub, role="local", groups=(), auth_mode="local")


async def get_current_user_id(
    principal: Annotated[Principal, Depends(get_current_principal)],
) -> str:
    """FastAPI dependency: the authenticated subject, in either auth mode."""
    return principal.sub
