"""FastAPI router for PINN thermal inference (/predict and /api/predict) endpoints."""

from functools import lru_cache
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends
import numpy as np

from app.exceptions import ModelNotReadyError
from app.schemas import (
    SequencePredictionRequest,
    ThermalPredictionRequest,
    ThermalPredictionResponse,
)
from ml.inference import PINNPredictor
from ml.pinn_service import PINNService

_REPO_ROOT = Path(__file__).resolve().parents[3]
_METRICS_DIR = _REPO_ROOT / "results" / "metrics"
_DEFAULT_V03_CKPT = _REPO_ROOT / "results" / "pinn_v03_lbfgs" / "pinn_v03_model.pt"

router = APIRouter(tags=["Inference"])


@lru_cache(maxsize=1)
def get_pinn_service() -> PINNService:
    """Provide a cached PINNService instance for inference requests."""
    return PINNService()


@lru_cache(maxsize=1)
def get_pinn_predictor() -> Optional[PINNPredictor]:
    """Provide a startup-cached PINNPredictor loaded with trained v0.3 weights."""
    if _DEFAULT_V03_CKPT.exists():
        return PINNPredictor(_DEFAULT_V03_CKPT)
    return None


def _run_prediction(
    coords: List[List[float]],
    time_steps: List[float],
    compute_residual: bool,
    service: PINNService,
    predictor: Optional[PINNPredictor],
) -> Dict[str, Any]:
    if predictor is not None:
        start = time.perf_counter()
        coords_arr = np.asarray(coords, dtype=np.float64)
        fields: List[Dict[str, Any]] = []
        for t_val in time_steps:
            temps = np.asarray(predictor.predict(coords_arr, float(t_val)), dtype=np.float64).reshape(-1)
            temps_list = [float(v) for v in temps]
            fields.append(
                {
                    "t": float(t_val),
                    "temperatures_k": temps_list,
                    "min_temp_k": float(min(temps_list)),
                    "max_temp_k": float(max(temps_list)),
                }
            )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        result: Dict[str, Any] = {
            "model_version": "pinn-v0.3-lbfgs",
            "num_coordinates": len(coords),
            "time_steps": [float(t) for t in time_steps],
            "fields": fields,
            "inference_time_ms": round(elapsed_ms, 3),
        }
        if compute_residual and service is not None and service.model is not None:
            fallback = service.predict(coordinates=coords, time_steps=time_steps, compute_residual=True)
            result["pde_residual"] = fallback.get("pde_residual")
        return result

    if service is None or service.model is None:
        raise ModelNotReadyError("PINN inference engine is not initialized.")

    return service.predict(
        coordinates=coords,
        time_steps=time_steps,
        compute_residual=compute_residual,
    )


@router.post("/predict", response_model=ThermalPredictionResponse)
@router.post("/api/predict", response_model=ThermalPredictionResponse)
def predict_temperature(
    payload: ThermalPredictionRequest,
    service: PINNService = Depends(get_pinn_service),
    predictor: Optional[PINNPredictor] = Depends(get_pinn_predictor),
) -> Dict[str, Any]:
    """Evaluate PINN temperature predictions for batch (x, y, z) coordinates and time steps."""
    coords = [[c.x, c.y, c.z] for c in payload.coordinates]
    return _run_prediction(coords, payload.time_steps, payload.compute_residual, service, predictor)


@router.post("/api/predict/sequence", response_model=ThermalPredictionResponse)
def predict_temperature_sequence(
    payload: SequencePredictionRequest,
    service: PINNService = Depends(get_pinn_service),
    predictor: Optional[PINNPredictor] = Depends(get_pinn_predictor),
) -> Dict[str, Any]:
    """Batch time-series inference across t in [t_start, t_end] (default 0..10s, 21 steps)."""
    if payload.t_end <= payload.t_start:
        raise ValueError("t_end must be greater than t_start.")
    coords = [[c.x, c.y, c.z] for c in payload.coordinates]
    time_steps = [round(float(t), 4) for t in np.linspace(payload.t_start, payload.t_end, payload.num_steps)]
    return _run_prediction(coords, time_steps, payload.compute_residual, service, predictor)


@router.get("/predict/status")
@router.get("/api/predict/status")
def get_inference_status(
    service: PINNService = Depends(get_pinn_service),
    predictor: Optional[PINNPredictor] = Depends(get_pinn_predictor),
) -> Dict[str, Any]:
    """Return active PINN model metadata, device, and hyperparameter configuration."""
    status = service.get_status()
    status["predictor_cached"] = predictor is not None
    if predictor is not None:
        status["checkpoint_loaded"] = True
        status["checkpoint_path"] = str(predictor.checkpoint_path.name)
    return status


@router.get("/predict/metrics")
@router.get("/api/predict/metrics")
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
