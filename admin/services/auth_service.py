import base64
import hashlib
import hmac
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, Request, Response
import jwt


@dataclass(frozen=True)
class UserContext:
    user_id: str
    organization_id: str
    email: str | None = None


def _cookie_settings():
    secure_default = os.getenv("APP_ENV", "development").lower() == "production"
    raw_secure = os.getenv("AUTH_COOKIE_SECURE")
    secure = secure_default if raw_secure is None else raw_secure.lower() == "true"
    if os.getenv("APP_ENV", "development").lower() == "production" and not secure:
        raise HTTPException(
            status_code=503,
            detail="Authentication is not configured.",
        )
    session_name = "__Host-session" if secure else "session"
    csrf_name = "__Host-csrf" if secure else "csrf_token"
    return secure, session_name, csrf_name


def get_session_token(request: Request):
    _, session_name, _ = _cookie_settings()
    return request.cookies.get(session_name) or request.cookies.get(
        "__Host-session"
    ) or request.cookies.get("session", "")


def create_csrf_token(session_token: str):
    secret, _ = _token_settings()
    digest = hmac.new(
        secret.encode("utf-8"),
        b"document-ai-csrf:" + session_token.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def set_session_cookies(response: Response, session_token: str, csrf_token: str):
    secure, session_name, csrf_name = _cookie_settings()
    _, expiry_minutes = _token_settings()
    options = {
        "max_age": expiry_minutes * 60,
        "path": "/",
        "secure": secure,
        "samesite": "lax",
    }
    response.set_cookie(
        session_name,
        session_token,
        httponly=True,
        **options,
    )
    response.set_cookie(
        csrf_name,
        csrf_token,
        httponly=False,
        **options,
    )


def set_csrf_cookie(response: Response, csrf_token: str):
    secure, _, csrf_name = _cookie_settings()
    _, expiry_minutes = _token_settings()
    response.set_cookie(
        csrf_name,
        csrf_token,
        max_age=expiry_minutes * 60,
        path="/",
        secure=secure,
        httponly=False,
        samesite="lax",
    )


def clear_session_cookies(response: Response):
    secure, session_name, csrf_name = _cookie_settings()
    for cookie_name in {session_name, csrf_name, "__Host-session", "session", "__Host-csrf", "csrf_token"}:
        response.delete_cookie(
            cookie_name,
            path="/",
            secure=secure,
            httponly=cookie_name in {"__Host-session", "session"},
            samesite="lax",
        )


def validate_csrf(request: Request, session_token: str):
    _, _, csrf_name = _cookie_settings()
    cookie_token = request.cookies.get(csrf_name, "")
    if not cookie_token:
        cookie_token = request.cookies.get("__Host-csrf", "") or request.cookies.get(
            "csrf_token", ""
        )
    header_token = request.headers.get("X-CSRF-Token", "")
    expected_token = create_csrf_token(session_token)
    if not (
        cookie_token
        and header_token
        and hmac.compare_digest(cookie_token, header_token)
        and hmac.compare_digest(cookie_token, expected_token)
    ):
        raise HTTPException(
            status_code=403,
            detail="A valid CSRF token is required.",
        )


def _get_env(name, *fallbacks):
    for env_name in (name, *fallbacks):
        value = os.getenv(env_name)
        if value is not None:
            return value
    return ""


def _token_settings():
    secret = _get_env("JWT_SECRET_KEY", "AUTH_JWT_SECRET")
    raw_expiry = _get_env(
        "JWT_ACCESS_TOKEN_EXPIRE_MINUTES",
        "AUTH_JWT_ACCESS_TOKEN_EXPIRE_MINUTES",
    ) or "30"
    try:
        expiry_minutes = int(raw_expiry)
    except ValueError:
        expiry_minutes = 0
    if (
        len(secret.encode("utf-8")) < 32
        or secret.startswith("replace-with-")
        or not 1 <= expiry_minutes <= 1440
    ):
        raise HTTPException(
            status_code=503,
            detail="Authentication is not configured.",
        )
    return secret, expiry_minutes


def create_access_token(user: UserContext):
    secret, expiry_minutes = _token_settings()
    now = datetime.now(timezone.utc)
    claims = {
        "sub": user.user_id,
        "org_id": user.organization_id,
        "email": user.email,
        "iat": now,
        "exp": now + timedelta(minutes=expiry_minutes),
    }
    issuer = _get_env("AUTH_JWT_ISSUER", "JWT_ISSUER")
    audience = _get_env("AUTH_JWT_AUDIENCE", "JWT_AUDIENCE")
    if issuer:
        claims["iss"] = issuer
    if audience:
        claims["aud"] = audience
    return jwt.encode(claims, secret, algorithm="HS256"), expiry_minutes * 60


def _verified_claims(token):
    if len(token) > 16384:
        raise HTTPException(
            status_code=401,
            detail="A valid sign-in is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    secret = _get_env("JWT_SECRET_KEY", "AUTH_JWT_SECRET")
    issuer = _get_env("AUTH_JWT_ISSUER", "JWT_ISSUER")
    audience = _get_env("AUTH_JWT_AUDIENCE", "JWT_AUDIENCE")
    _, _ = _token_settings()
    if not secret:
        raise HTTPException(
            status_code=503,
            detail="Authentication is not configured.",
        )

    try:
        return jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            issuer=issuer or None,
            audience=audience or None,
            options={
                "require": ["exp", "sub", "org_id"],
                "verify_iss": bool(issuer),
                "verify_aud": bool(audience),
            },
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=401,
            detail="A valid sign-in is required.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from None


def require_current_user(request: Request) -> UserContext:
    authorization = request.headers.get("Authorization", "")
    scheme, _, token = authorization.partition(" ")
    bearer_token = token if scheme.lower() == "bearer" and token else ""
    session_token = get_session_token(request)
    token = bearer_token or session_token
    if not token:
        raise HTTPException(
            status_code=401,
            detail="A valid sign-in is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    claims = _verified_claims(token)
    user_id = claims.get("sub")
    organization_id = claims.get("org_id")
    if (
        not isinstance(user_id, str)
        or not user_id.strip()
        or not isinstance(organization_id, str)
        or not organization_id.strip()
    ):
        raise HTTPException(
            status_code=401,
            detail="A valid sign-in is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    email = claims.get("email")
    if email is not None and (not isinstance(email, str) or not email.strip()):
        email = None
    if not bearer_token and request.method not in {"GET", "HEAD", "OPTIONS"}:
        validate_csrf(request, session_token)
    return UserContext(
        user_id=user_id,
        organization_id=organization_id,
        email=email,
    )
