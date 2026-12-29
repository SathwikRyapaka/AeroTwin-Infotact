"""SQLAlchemy database configuration supporting Supabase PostgreSQL and local SQLite fallback."""

import os
from pathlib import Path
from typing import Any, Dict, Generator

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, declarative_base, sessionmaker

_BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(_BACKEND_DIR / ".env")

_RAW_URL = os.getenv("DATABASE_URL", "").strip()
if _RAW_URL.startswith("postgres://"):
    _RAW_URL = _RAW_URL.replace("postgres://", "postgresql://", 1)

_use_pg8000_ssl = False
if _RAW_URL.startswith("postgresql://"):
    _RAW_URL = _RAW_URL.replace("postgresql://", "postgresql+pg8000://", 1)
    if "sslmode=require" in _RAW_URL:
        _RAW_URL = _RAW_URL.replace("?sslmode=require", "").replace("&sslmode=require", "")
        _use_pg8000_ssl = True

DATABASE_URL = _RAW_URL or f"sqlite:///{(_BACKEND_DIR / 'aerotwin_local.db').as_posix()}"
IS_SQLITE = DATABASE_URL.startswith("sqlite")

_connect_args: Dict[str, Any] = {"check_same_thread": False} if IS_SQLITE else {}
if _use_pg8000_ssl:
    import ssl

    _ssl_ctx = ssl.create_default_context()
    _ssl_ctx.check_hostname = False
    _ssl_ctx.verify_mode = ssl.CERT_NONE
    _connect_args["ssl_context"] = _ssl_ctx

engine = create_engine(
    DATABASE_URL,
    connect_args=_connect_args,
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def init_db() -> None:
    """Create database tables if they do not already exist."""
    import app.db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_db_status() -> Dict[str, Any]:
    """Check database connectivity and return active backend metadata."""
    backend_type = "sqlite_fallback" if IS_SQLITE else "supabase_postgres"
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"connected": True, "backend": backend_type}
    except Exception as exc:
        return {"connected": False, "backend": backend_type, "error": str(exc)}
