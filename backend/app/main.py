"""FastAPI application entry point for AeroTwin."""

from datetime import datetime, timezone
import time
from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.exceptions import register_exception_handlers
from app.logging_config import setup_logging
from app.schemas import BladeMeshResponse, HealthResponse
from data.blade_coordinates import generate_blade_mesh

logger = setup_logging(settings.log_level)

app = FastAPI(
    title=settings.project_name,
    version=settings.project_version,
    description=settings.description,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)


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


@app.get("/blade/mesh", response_model=BladeMeshResponse, tags=["Geometry"])
def get_blade_mesh(
    span_segments: int = Query(default=24, ge=4, le=120),
    chord_segments: int = Query(default=32, ge=8, le=120),
    twist_degrees: float = Query(default=38.0, ge=0.0, le=90.0),
    tip_taper: float = Query(default=0.32, ge=0.0, le=0.8),
):
    """Serve parametric 3D twisted turbine blade vertex coordinates and face indices."""
    mesh = generate_blade_mesh(
        span_segments=span_segments,
        chord_segments=chord_segments,
        twist_degrees=twist_degrees,
        tip_taper=tip_taper,
    )
    return {
        "vertices": mesh["vertices"],
        "indices": mesh["indices"],
        "vertex_count": len(mesh["vertices"]),
        "face_count": len(mesh["indices"]),
        "parameters": {
            "span_segments": float(span_segments),
            "chord_segments": float(chord_segments),
            "twist_degrees": float(twist_degrees),
            "tip_taper": float(tip_taper),
        },
    }
