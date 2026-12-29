"""FastAPI router for 3D turbine blade mesh geometry endpoints."""

from fastapi import APIRouter, Query

from app.schemas import BladeMeshResponse
from data.blade_coordinates import generate_blade_mesh
from data.external_datasets import get_dataset_v03_frames, get_dataset_v03_mesh, get_nasa_eee_rotor1_mesh

router = APIRouter(prefix="/blade", tags=["Geometry"])


@router.get("/mesh", response_model=BladeMeshResponse)
def get_blade_mesh(
    source: str = Query(default="parametric", pattern="^(parametric|nasa_eee_rotor1|dataset_v03)$"),
    span_segments: int = Query(default=24, ge=4, le=200),
    chord_segments: int = Query(default=32, ge=8, le=200),
    twist_degrees: float = Query(default=38.0, ge=0.0, le=90.0),
    tip_taper: float = Query(default=0.32, ge=0.0, le=0.8),
):
    """Serve 3D turbine blade vertex coordinates and face indices."""
    if source == "dataset_v03":
        mesh = get_dataset_v03_mesh()
        return {
            "vertices": mesh["vertices"],
            "indices": mesh["indices"],
            "vertex_count": len(mesh["vertices"]),
            "face_count": len(mesh["indices"]),
            "parameters": {"source_id": 3.0},
        }

    if source == "nasa_eee_rotor1":
        mesh = get_nasa_eee_rotor1_mesh()
        return {
            "vertices": mesh["vertices"],
            "indices": mesh["indices"],
            "vertex_count": len(mesh["vertices"]),
            "face_count": len(mesh["indices"]),
            "parameters": {"source_id": 1.0},
        }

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


@router.get("/mesh/v03/frames")
def get_blade_v03_frames():
    """Return Dataset v0.3 FEM Kelvin temperature frames (21 time steps, 0..10s)."""
    return get_dataset_v03_frames()
