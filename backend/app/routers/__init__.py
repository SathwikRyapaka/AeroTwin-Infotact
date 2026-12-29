"""FastAPI router modules for AeroTwin."""

from app.routers.blade import router as blade_router
from app.routers.datasets import router as datasets_router
from app.routers.db import router as db_router
from app.routers.predict import router as predict_router

__all__ = ["blade_router", "datasets_router", "db_router", "predict_router"]
