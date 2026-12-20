"""FastAPI router for PINN thermal inference (/predict) endpoints."""

from functools import lru_cache
from typing import Any, Dict

from fastapi import APIRouter, Depends

from app.exceptions import ModelNotReadyError
from app.schemas import ThermalPredictionRequest, ThermalPredictionResponse
from ml.pinn_service import PINNService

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
