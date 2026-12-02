import time

from sqlalchemy import (Boolean, Column, DateTime, Float, ForeignKey, Integer, String,
                        create_engine, func)
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import DATABASE_URL

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(64), unique=True, nullable=False)
    # On ne stocke jamais la cle en clair, seulement son hash SHA-256
    api_key_hash = Column(String(64), unique=True, index=True, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, server_default=func.now())


class UsageLog(Base):
    __tablename__ = "usage_logs"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=False)
    endpoint = Column(String(64), nullable=False)
    status_code = Column(Integer, nullable=False)
    latency_ms = Column(Float, nullable=False)
    predicted_class = Column(String(128))
    model_version = Column(String(16))
    instance = Column(String(64))  # hostname du replica qui a repondu
    created_at = Column(DateTime, server_default=func.now(), index=True)


def init_db(retries: int = 10):
    """Cree les tables (Postgres peut ne pas etre pret au demarrage, d'ou les retries)."""
    for attempt in range(1, retries + 1):
        try:
            Base.metadata.create_all(engine)
            return
        except Exception as exc:  # noqa: BLE001
            print(f"[db] tentative {attempt}/{retries} echouee: {exc}")
            time.sleep(2)
    raise RuntimeError("Impossible d'initialiser la base")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
