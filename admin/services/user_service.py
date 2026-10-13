import re
import uuid
from datetime import datetime, timezone

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from pymongo.errors import DuplicateKeyError

from services.auth_service import (
    UserContext,
    create_access_token,
    create_csrf_token,
)
from services.mongodb_service import get_users_collection


_password_hasher = PasswordHasher()
_email_pattern = re.compile(r"^[^@\s]{1,64}@[^@\s.]+(?:\.[^@\s.]+)+$")


class EmailAlreadyRegistered(Exception):
    pass


def normalize_email(email):
    normalized = email.strip().casefold()
    if len(normalized) > 254 or not _email_pattern.fullmatch(normalized):
        raise ValueError("Enter a valid email address.")
    return normalized


def _users():
    return get_users_collection()


def register_user(email, password):
    normalized_email = normalize_email(email)
    if not isinstance(password, str) or not 12 <= len(password) <= 128:
        raise ValueError("Password must be between 12 and 128 characters.")

    user = {
        "email": normalized_email,
        "password_hash": _password_hasher.hash(password),
        "organization_id": str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc),
    }
    try:
        result = _users().insert_one(user)
    except DuplicateKeyError as exc:
        raise EmailAlreadyRegistered from exc
    user["user_id"] = str(result.inserted_id)
    return user


def authenticate_user(email, password):
    normalized_email = normalize_email(email)
    user = _users().find_one({"email": normalized_email})
    if not user or not isinstance(password, str):
        return None

    try:
        valid = _password_hasher.verify(user["password_hash"], password)
    except (VerifyMismatchError, VerificationError, InvalidHashError, KeyError):
        return None
    if not valid:
        return None

    user["user_id"] = str(user["_id"])
    return user


def user_identity(user):
    context = UserContext(
        user_id=user["user_id"],
        organization_id=user["organization_id"],
        email=user["email"],
    )
    token, expires_in = create_access_token(context)
    return (
        {
            "expires_in": expires_in,
            "user": {
                "user_id": context.user_id,
                "organization_id": context.organization_id,
                "email": context.email,
            },
        },
        token,
        create_csrf_token(token),
    )
