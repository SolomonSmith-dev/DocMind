"""Auth endpoints.

- POST /api/auth/token: issue a local JWT (403 in field mode)
- GET /api/me: the caller's Principal
- GET /api/auth/config: unauthenticated SPA login settings
"""

from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.util import get_remote_address

from docmind.core.auth import (
    Principal,
    authenticate_user,
    create_access_token,
    get_current_principal,
)
from docmind.users import MAX_PASSWORD_BYTES, UserStore, users_db_path

router = APIRouter()
logger = structlog.get_logger()
limiter = Limiter(key_func=get_remote_address)


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class MeResponse(BaseModel):
    sub: str
    username: str
    role: str
    groups: list[str]
    auth_mode: str


class AuthConfigResponse(BaseModel):
    field_mode: bool
    oidc_authority: str
    oidc_client_id: str
    oidc_redirect_path: str


@router.post("/auth/token", response_model=TokenResponse)
@limiter.limit("10/minute")
async def issue_token(request: Request, body: TokenRequest):
    """Issue a JWT access token for a valid username/password pair.

    The token must be sent as `Authorization: Bearer <token>` on all
    subsequent /api/* requests (except /health).
    """
    settings = request.app.state.settings
    if settings.field_mode:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Local login is disabled; sign in with SSO",
        )
    # Users made by `docmind create-user` come first. The env-var accounts in
    # app.state.users are a fallback until config.py can drop them (ADR-0002).
    # A name in SQLite is decided there: it never falls through to an env account.
    store = UserStore(users_db_path(settings.upload_dir))
    subject = store.authenticate(body.username, body.password)
    if (
        subject is None
        and not store.exists(body.username)
        # bcrypt 5 raises on more than 72 bytes; core/auth.py has no guard.
        and len(body.password.encode()) <= MAX_PASSWORD_BYTES
        and authenticate_user(body.username, body.password, request.app.state.users)
    ):
        subject = body.username

    if subject is None:
        logger.warning("login_failed", username=body.username)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(
        subject=subject,
        secret_key=settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
        expire_minutes=settings.jwt_expire_minutes,
    )

    logger.info("token_issued", username=subject)
    return TokenResponse(access_token=token)


@router.get("/me", response_model=MeResponse)
def me(principal: Annotated[Principal, Depends(get_current_principal)]):
    return MeResponse(
        sub=principal.sub,
        username=principal.username,
        role=principal.role,
        groups=list(principal.groups),
        auth_mode=principal.auth_mode,
    )


@router.get("/auth/config", response_model=AuthConfigResponse)
async def auth_config(request: Request):
    settings = request.app.state.settings
    return AuthConfigResponse(
        field_mode=settings.field_mode,
        oidc_authority=settings.oidc_issuer_url,
        oidc_client_id=settings.oidc_client_id,
        oidc_redirect_path=settings.oidc_redirect_path,
    )
