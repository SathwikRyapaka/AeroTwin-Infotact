"""FastAPI application entry point for AeroTwin."""

from datetime import datetime, timezone
import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.config import settings
from app.database import init_db
from app.exceptions import register_exception_handlers
from app.logging_config import setup_logging
from app.routers import blade_router, datasets_router, db_router, predict_router
from app.schemas import HealthResponse

logger = setup_logging(settings.log_level)

app = FastAPI(
    title=settings.project_name,
    version=settings.project_version,
    description=settings.description,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=r"(http://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)(:\d+)?|https://[a-zA-Z0-9-]+\.onrender\.com)",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1024)

register_exception_handlers(app)
try:
    init_db()
except Exception as exc:
    logger.warning("Database initialization skipped/deferred: %s", exc)

app.include_router(blade_router)
app.include_router(datasets_router)
app.include_router(db_router)
app.include_router(predict_router)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log incoming HTTP requests and response latencies."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "%s %s -> %d (%.2f ms)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Return service health status and runtime metadata."""
    return {
        "status": "healthy",
        "service": settings.project_name,
        "version": settings.project_version,
        "environment": settings.environment,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
