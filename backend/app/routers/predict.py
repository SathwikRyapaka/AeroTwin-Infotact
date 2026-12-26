"""FastAPI router for PINN thermal inference (/predict) endpoints."""

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Depends

from app.exceptions import ModelNotReadyError
from app.schemas import ThermalPredictionRequest, ThermalPredictionResponse
from ml.pinn_service import PINNService

_METRICS_DIR = Path(__file__).resolve().parents[3] / "results" / "metrics"

router = APIRouter(tags=["Inference"])


@lru_cache(maxsize=1)
def get_pinn_service() -> PINNService:
    """Provide a cached PINNService instance for inference requests."""
    return PINNService()


@router.post("/predict", response_model=ThermalPredictionResponse)
def predict_temperature(
    payload: ThermalPredictionRequest,
    service: PINNService = Depends(get_pinn_service),
) -> Dict[str, Any]:
    """Evaluate PINN temperature predictions for batch (x, y, z) coordinates and time steps."""
    if service is None or service.model is None:
        raise ModelNotReadyError("PINN inference engine is not initialized.")

    coords = [[c.x, c.y, c.z] for c in payload.coordinates]
    return service.predict(
        coordinates=coords,
        time_steps=payload.time_steps,
        compute_residual=payload.compute_residual,
    )


@router.get("/predict/status")
def get_inference_status(
    service: PINNService = Depends(get_pinn_service),
) -> Dict[str, Any]:
    """Return active PINN model metadata, device, and hyperparameter configuration."""
    return service.get_status()


@router.get("/predict/metrics")
def get_training_metrics() -> Dict[str, Any]:
    """Return epoch-by-epoch PINN training history and Mid-Project Physics Audit summary."""
    hist_path = _METRICS_DIR / "pinn_v03_midreview_history.json"
    audit_path = _METRICS_DIR / "midreview_physics_audit.json"

    history_data: Dict[str, Any] = {}
    if hist_path.exists():
        history_data = json.loads(hist_path.read_text(encoding="utf-8"))

    audit_data: Dict[str, Any] = {}
    if audit_path.exists():
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))

    return {
        "run_id": history_data.get("run_id", "pinn_v03_midreview"),
        "num_epochs": history_data.get("num_epochs", 0),
        "history": history_data.get("history", []),
        "audit": audit_data,
    }
