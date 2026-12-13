"""Project configuration for the AeroTwin FastAPI backend."""

import os
from typing import List
from pydantic import BaseModel


def _parse_origins(raw: str) -> List[str]:
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


class Settings(BaseModel):
    """Application settings loaded from environment variables with defaults."""

    project_name: str = os.getenv("AEROTWIN_PROJECT_NAME", "AeroTwin PINN Backend")
    project_version: str = os.getenv("AEROTWIN_VERSION", "0.1.0")
    description: str = (
        "Physics-Informed Neural Network (PINN) backend for 3D turbine blade "
        "thermal stress simulation and Digital Twin telemetry."
    )
    environment: str = os.getenv("AEROTWIN_ENV", "development")
    log_level: str = os.getenv("AEROTWIN_LOG_LEVEL", "INFO")
    api_prefix: str = os.getenv("AEROTWIN_API_PREFIX", "/api/v1")
    host: str = os.getenv("AEROTWIN_HOST", "0.0.0.0")
    port: int = int(os.getenv("AEROTWIN_PORT", "8000"))
    cors_origins: List[str] = _parse_origins(
        os.getenv(
            "AEROTWIN_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        )
    )


settings = Settings()
