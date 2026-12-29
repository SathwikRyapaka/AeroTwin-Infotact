"""FastAPI router exposing integrated external datasets (NASA EEE, SISSA, AgentFEM)."""

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Query

from data.external_datasets import get_dataset_preview, list_external_datasets

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.get("/external")
def get_external_datasets() -> Dict[str, List[Dict[str, Any]]]:
    """List all 4 integrated external datasets and their local ingestion status."""
    return {"datasets": list_external_datasets()}


@router.get("/external/{dataset_id}/preview")
def preview_external_dataset(
    dataset_id: str,
    limit: int = Query(default=8, ge=1, le=50),
) -> Dict[str, Any]:
    """Return parsed sample records or metadata for a specific external dataset."""
    try:
        return get_dataset_preview(dataset_id, limit=limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
