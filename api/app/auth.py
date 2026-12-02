import hashlib
import secrets

from fastapi import Depends, Header, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session

from .config import ADMIN_TOKEN
from .db import User, get_db

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def hash_key(key: str) -> str:
    # Les cles sont longues et aleatoires : un SHA-256 suffit (pas besoin de bcrypt)
    return hashlib.sha256(key.encode()).hexdigest()


def generate_key() -> str:
    return "pk_" + secrets.token_urlsafe(32)


def get_current_user(api_key: str | None = Security(api_key_header),
                     db: Session = Depends(get_db)) -> User:
    if not api_key:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Header X-API-Key manquant")
    user = db.query(User).filter_by(api_key_hash=hash_key(api_key), is_active=True).first()
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Cle API invalide")
    return user


def require_admin(x_admin_token: str | None = Header(default=None)):
    if not ADMIN_TOKEN or not x_admin_token or not secrets.compare_digest(x_admin_token, ADMIN_TOKEN):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin token invalide")
