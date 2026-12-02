"""Cree un utilisateur et affiche sa cle API (une seule fois).

    docker compose exec api python -m app.create_user alice
"""
import sys

from .auth import generate_key, hash_key
from .db import SessionLocal, User, init_db

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m app.create_user <username>")
    init_db()
    key = generate_key()
    with SessionLocal() as db:
        db.add(User(username=sys.argv[1], api_key_hash=hash_key(key)))
        db.commit()
    print(f"Utilisateur {sys.argv[1]} cree. Cle API (a garder) :\n{key}")
