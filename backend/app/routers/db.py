"""FastAPI router for Supabase / SQLAlchemy persistence endpoints."""

import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import get_db, get_db_status
from app.db_models import DatasetUploadRecord, SimulationRun

router = APIRouter(prefix="/db", tags=["Database"])


class SimulationRunCreate(BaseModel):
    project_name: str = Field(default="Inconel 718 HPT Blade (v0.3)", max_length=160)
    mesh_source: str = Field(default="dataset_v03", max_length=64)
    inlet_temp_k: float = Field(default=1250.0, gt=0.0)
    conductivity: float = Field(default=11.4, gt=0.0)
    time_sec: float = Field(default=3.5, ge=0.0)
    min_temp_k: Optional[float] = None
    max_temp_k: Optional[float] = None
    pde_residual: Optional[float] = None
    inference_time_ms: Optional[float] = None


class DatasetRecordCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    source_type: str = Field(default="uploaded_csv", max_length=64)
    row_count: int = Field(default=0, ge=0)
    missing_count: int = Field(default=0, ge=0)
    columns: List[str] = Field(default_factory=list)


@router.get("/status")
def database_status(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return Supabase/SQLite connection health and persisted record counts."""
    status = get_db_status()
    if status.get("connected"):
        status["simulation_runs"] = db.query(SimulationRun).count()
        status["dataset_uploads"] = db.query(DatasetUploadRecord).count()
    return status


@router.post("/simulations")
def create_simulation_run(
    payload: SimulationRunCreate,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Persist a simulation / PINN inference run to Supabase."""
    row = SimulationRun(**payload.model_dump())
    db.add(row)
    db.commit()
    db.refresh(row)
    return {
        "id": row.id,
        "project_name": row.project_name,
        "mesh_source": row.mesh_source,
        "inlet_temp_k": row.inlet_temp_k,
        "conductivity": row.conductivity,
        "time_sec": row.time_sec,
        "min_temp_k": row.min_temp_k,
        "max_temp_k": row.max_temp_k,
        "pde_residual": row.pde_residual,
        "inference_time_ms": row.inference_time_ms,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@router.get("/simulations")
def list_simulation_runs(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> Dict[str, List[Dict[str, Any]]]:
    """List recent simulation runs from Supabase."""
    rows = db.query(SimulationRun).order_by(SimulationRun.id.desc()).limit(limit).all()
    return {
        "simulations": [
            {
                "id": r.id,
                "project_name": r.project_name,
                "mesh_source": r.mesh_source,
                "inlet_temp_k": r.inlet_temp_k,
                "conductivity": r.conductivity,
                "time_sec": r.time_sec,
                "min_temp_k": r.min_temp_k,
                "max_temp_k": r.max_temp_k,
                "pde_residual": r.pde_residual,
                "inference_time_ms": r.inference_time_ms,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }


@router.post("/datasets")
def create_dataset_record(
    payload: DatasetRecordCreate,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Persist uploaded dataset metadata to Supabase."""
    row = DatasetUploadRecord(
        name=payload.name,
        source_type=payload.source_type,
        row_count=payload.row_count,
        missing_count=payload.missing_count,
        columns_json=json.dumps(payload.columns),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return {
        "id": row.id,
        "name": row.name,
        "source_type": row.source_type,
        "row_count": row.row_count,
        "missing_count": row.missing_count,
        "columns": json.loads(row.columns_json),
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@router.get("/datasets")
def list_dataset_records(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> Dict[str, List[Dict[str, Any]]]:
    """List persisted dataset upload metadata from Supabase."""
    rows = db.query(DatasetUploadRecord).order_by(DatasetUploadRecord.id.desc()).limit(limit).all()
    return {
        "datasets": [
            {
                "id": r.id,
                "name": r.name,
                "source_type": r.source_type,
                "row_count": r.row_count,
                "missing_count": r.missing_count,
                "columns": json.loads(r.columns_json),
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }
