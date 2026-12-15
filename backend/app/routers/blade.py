"""FastAPI router for 3D turbine blade mesh geometry endpoints."""

from fastapi import APIRouter, Query

from app.schemas import BladeMeshResponse
from data.blade_coordinates import generate_blade_mesh

router = APIRouter(prefix="/blade", tags=["Geometry"])


@router.get("/mesh", response_model=BladeMeshResponse)
def get_blade_mesh(
    span_segments: int = Query(default=24, ge=4, le=200),
    chord_segments: int = Query(default=32, ge=8, le=200),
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
