"""Shared pytest fixtures for AeroTwin backend tests."""

from fastapi.testclient import TestClient
import pytest

from app.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Provide a FastAPI TestClient instance for API tests."""
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def sample_coordinates():
    """Return representative 3D turbine blade spatial coordinates."""
    return [
        {"x": 0.0, "y": 0.0, "z": 0.0},
        {"x": 0.25, "y": 1.1, "z": 0.05},
        {"x": -0.15, "y": 2.0, "z": -0.02},
    ]


@pytest.fixture
def sample_time_steps():
    """Return representative simulation time steps in seconds."""
    return [0.0, 2.5, 5.0, 10.0]
