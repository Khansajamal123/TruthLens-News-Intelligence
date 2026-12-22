import base64
import hashlib
import hmac
import os
import secrets
import time
from pathlib import Path

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.database import User, get_db

SECRET_PATH = Path(__file__).resolve().parent / ".secret"
if os.getenv("TRUTHLENS_SECRET_KEY"):
    SECRET = os.environ["TRUTHLENS_SECRET_KEY"].encode()
else:
    if not SECRET_PATH.exists():
        SECRET_PATH.write_bytes(secrets.token_bytes(32))
    SECRET = SECRET_PATH.read_bytes()

bearer = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310_000)
    return base64.urlsafe_b64encode(salt + digest).decode()


def verify_password(password: str, stored: str) -> bool:
    try:
        payload = base64.urlsafe_b64decode(stored.encode())
        salt, expected = payload[:16], payload[16:]
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310_000)
    return hmac.compare_digest(actual, expected)


def create_token(user_id: int) -> str:
    payload = f"{user_id}:{int(time.time()) + 60 * 60 * 24 * 7}".encode()
    encoded = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    signature = hmac.new(SECRET, encoded.encode(), hashlib.sha256).digest()
    return f"{encoded}.{base64.urlsafe_b64encode(signature).decode().rstrip('=')}"


def _decode_token(token: str) -> int:
    try:
        encoded, signature = token.split(".", 1)
        expected = hmac.new(SECRET, encoded.encode(), hashlib.sha256).digest()
        supplied = base64.urlsafe_b64decode(signature + "=" * (-len(signature) % 4))
        if not hmac.compare_digest(supplied, expected):
            raise ValueError("Invalid signature")
        payload = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode()
        user_id, expiry = map(int, payload.split(":"))
        if expiry < time.time():
            raise ValueError("Expired token")
        return user_id
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired session. Please sign in again.") from exc


def optional_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_db),
) -> User | None:
    if credentials is None:
        return None
    user = db.get(User, _decode_token(credentials.credentials))
    if user is None:
        raise HTTPException(status_code=401, detail="Account no longer exists.")
    return user


def require_user(user: User | None = Depends(optional_user)) -> User:
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in to access saved history.")
    return user
