"""Pydantic request and response schemas for AeroTwin PINN thermal predictions."""

import math
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class SpatialCoordinate(BaseModel):
    """3D spatial coordinate (x, y, z) on or inside the turbine blade mesh."""

    x: float = Field(..., description="X coordinate in meters")
    y: float = Field(..., description="Y coordinate in meters")
    z: float = Field(..., description="Z coordinate in meters")

    @field_validator("x", "y", "z")
    @classmethod
    def check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Coordinate values must be finite numbers.")
        if abs(value) > 10.0:
            raise ValueError("Coordinate out of bounds: must lie within [-10.0, 10.0] meters.")
        return value


class ThermalPredictionRequest(BaseModel):
    """Request payload for querying PINN temperature predictions over space and time."""

    coordinates: List[SpatialCoordinate] = Field(
        ...,
        min_length=1,
        description="List of 3D spatial coordinates to evaluate.",
    )
    time_steps: List[float] = Field(
        ...,
        min_length=1,
        description="Simulation time steps in seconds (t >= 0).",
    )
    inlet_temp_k: float = Field(
        default=1250.0,
        gt=0.0,
        description="Inlet gas temperature boundary condition in Kelvin.",
    )
    thermal_conductivity: float = Field(
        default=11.4,
        gt=0.0,
        description="Baseline material thermal conductivity k0 in W/(m*K) (Inconel 718 v0.3).",
    )
    compute_residual: bool = Field(
        default=False,
        description="Whether to evaluate mean absolute PDE residual alongside predictions.",
    )

    @field_validator("time_steps")
    @classmethod
    def validate_time_steps(cls, values: List[float]) -> List[float]:
        for t in values:
            if not math.isfinite(t) or t < 0.0:
                raise ValueError("All time_steps must be finite and >= 0.0 seconds.")
        return values


class TemperaturePoint(BaseModel):
    """Single point-in-time temperature prediction at (x, y, z, t)."""

    x: float = Field(..., description="X coordinate in meters")
    y: float = Field(..., description="Y coordinate in meters")
    z: float = Field(..., description="Z coordinate in meters")
    t: float = Field(..., ge=0.0, description="Time step in seconds")
    temperature_k: float = Field(..., gt=0.0, description="Predicted temperature in Kelvin")


class TimeStepPrediction(BaseModel):
    """Predicted temperature field across all requested coordinates at a single time step."""

    t: float = Field(..., ge=0.0, description="Time step in seconds")
    temperatures_k: List[float] = Field(
        ...,
        min_length=1,
        description="Predicted temperatures (Kelvin) aligned with request coordinates.",
    )
    min_temp_k: float = Field(..., description="Minimum predicted temperature (K)")
    max_temp_k: float = Field(..., description="Maximum predicted temperature (K)")


class ThermalPredictionResponse(BaseModel):
    """Response payload containing PINN predicted temperature fields and solver telemetry."""

    model_version: str = Field(..., description="Identifier of the PINN checkpoint used")
    num_coordinates: int = Field(..., ge=1, description="Number of evaluated spatial points")
    time_steps: List[float] = Field(..., min_length=1, description="Evaluated time steps (s)")
    fields: List[TimeStepPrediction] = Field(
        ...,
        min_length=1,
        description="Temperature field predictions ordered by time_steps.",
    )
    inference_time_ms: float = Field(..., ge=0.0, description="Model inference latency in ms")
    pde_residual: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Mean squared PDE residual for physics-consistency audit",
    )


class HealthResponse(BaseModel):
    """Response schema for the GET /health endpoint."""

    status: str
    service: str
    version: str
    environment: str
    timestamp: str


class BladeMeshResponse(BaseModel):
    """Response schema for the GET /blade/mesh endpoint."""

    vertices: List[List[float]] = Field(..., description="3D vertex coordinates [x, y, z]")
    indices: List[List[int]] = Field(..., description="Triangle face vertex index triplets")
    vertex_count: int = Field(..., ge=1)
    face_count: int = Field(..., ge=1)
    parameters: Dict[str, float]


class SequencePredictionRequest(BaseModel):
    """Batch time-series prediction request across t in [t_start, t_end]."""

    coordinates: List[SpatialCoordinate] = Field(
        ...,
        min_length=1,
        description="List of 3D spatial coordinates to evaluate.",
    )
    t_start: float = Field(default=0.0, ge=0.0, description="Start time in seconds.")
    t_end: float = Field(default=10.0, gt=0.0, le=600.0, description="End time in seconds.")
    num_steps: int = Field(default=21, ge=2, le=101, description="Number of time steps across [t_start, t_end].")
    inlet_temp_k: float = Field(default=1250.0, gt=0.0)
    thermal_conductivity: float = Field(default=11.4, gt=0.0)
    compute_residual: bool = Field(default=False)
