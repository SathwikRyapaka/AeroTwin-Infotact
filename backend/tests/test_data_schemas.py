"""Unit tests for spatial coordinate, time-step, and temperature schemas."""

import math
from pydantic import ValidationError
import pytest

from app.schemas import (
    SpatialCoordinate,
    ThermalPredictionRequest,
    ThermalPredictionResponse,
    TimeStepPrediction,
)
from data.blade_coordinates import generate_blade_mesh, sample_blade_coordinates
from data.synthetic_dataset import generate_synthetic_thermal_dataset


def test_valid_thermal_prediction_request(sample_coordinates, sample_time_steps):
    req = ThermalPredictionRequest(
        coordinates=[SpatialCoordinate(**c) for c in sample_coordinates],
        time_steps=sample_time_steps,
        inlet_temp_k=1300.0,
        thermal_conductivity=30.0,
    )
    assert len(req.coordinates) == 3
    assert req.time_steps == [0.0, 2.5, 5.0, 10.0]


def test_rejects_non_finite_coordinate():
    with pytest.raises(ValidationError):
        SpatialCoordinate(x=math.nan, y=0.0, z=0.0)


def test_rejects_negative_time_step(sample_coordinates):
    with pytest.raises(ValidationError):
        ThermalPredictionRequest(
            coordinates=sample_coordinates,
            time_steps=[0.0, -0.5],
        )


def test_rejects_empty_coordinates(sample_time_steps):
    with pytest.raises(ValidationError):
        ThermalPredictionRequest(
            coordinates=[],
            time_steps=sample_time_steps,
        )


def test_valid_thermal_prediction_response(sample_time_steps):
    field = TimeStepPrediction(
        t=0.0,
        temperatures_k=[650.0, 720.5, 810.2],
        min_temp_k=650.0,
        max_temp_k=810.2,
    )
    resp = ThermalPredictionResponse(
        model_version="pinn-v0.1",
        num_coordinates=3,
        time_steps=[0.0],
        fields=[field],
        inference_time_ms=11.8,
        pde_residual=1.4e-4,
    )
    assert resp.num_coordinates == 3
    assert resp.fields[0].max_temp_k == pytest.approx(810.2)


def test_blade_coordinate_and_mesh_generator():
    mesh = generate_blade_mesh(span_segments=6, chord_segments=12)
    assert len(mesh["vertices"]) > 0
    assert len(mesh["indices"]) > 0

    samples = sample_blade_coordinates(n_surface=40, n_interior=60, seed=7)
    assert samples["surface"].shape == (40, 3)
    assert samples["interior"].shape == (60, 3)


def test_synthetic_thermal_dataset_generator():
    rows = generate_synthetic_thermal_dataset(n_sensors=10, n_time_steps=5, seed=7)
    assert len(rows) == 50
    required_keys = {"x", "y", "z", "t", "T_sensor"}
    assert required_keys.issubset(rows[0].keys())
