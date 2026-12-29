"""API, logging, and error-handler tests for AeroTwin FastAPI backend."""

import logging
import time
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.exceptions import InvalidMeshDataError, register_exception_handlers
from app.logging_config import setup_logging


def test_health_endpoint(client: TestClient):
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["service"] == "AeroTwin PINN Backend"
    assert "timestamp" in payload
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_not_found_returns_structured_error(client: TestClient):
    response = client.get("/nonexistent-route")
    assert response.status_code == 404
    payload = response.json()
    assert payload["error"] == "HTTPException"
    assert payload["path"] == "/nonexistent-route"
    assert "timestamp" in payload


def test_domain_exception_handler():
    test_app = FastAPI()
    register_exception_handlers(test_app)

    @test_app.get("/raise-mesh-error")
    def _raise_mesh_error():
        raise InvalidMeshDataError("Degenerate triangle in CAD mesh.")

    local_client = TestClient(test_app, raise_server_exceptions=False)
    response = local_client.get("/raise-mesh-error")
    assert response.status_code == 422
    payload = response.json()
    assert payload["error"] == "InvalidMeshDataError"
    assert payload["detail"] == "Degenerate triangle in CAD mesh."


def test_unhandled_exception_handler():
    test_app = FastAPI()
    register_exception_handlers(test_app)

    @test_app.get("/boom")
    def _boom():
        raise RuntimeError("Unexpected solver crash")

    local_client = TestClient(test_app, raise_server_exceptions=False)
    response = local_client.get("/boom")
    assert response.status_code == 500
    payload = response.json()
    assert payload["error"] == "InternalServerError"


def test_setup_logging_configures_logger():
    logger = setup_logging("DEBUG")
    assert logger.name == "aerotwin"
    assert logger.level == logging.DEBUG


def test_blade_mesh_endpoint(client: TestClient):
    response = client.get("/blade/mesh?span_segments=8&chord_segments=16")
    assert response.status_code == 200
    payload = response.json()
    assert payload["vertex_count"] == len(payload["vertices"])
    assert payload["face_count"] == len(payload["indices"])
    assert payload["vertex_count"] > 0
    assert payload["face_count"] > 0
    assert len(payload["vertices"][0]) == 3
    assert len(payload["indices"][0]) == 3


def test_blade_mesh_5000_plus_vertices_json_serialization(client: TestClient):
    start = time.perf_counter()
    response = client.get("/blade/mesh?span_segments=75&chord_segments=72")
    elapsed_s = time.perf_counter() - start

    assert response.status_code == 200
    payload = response.json()
    assert payload["vertex_count"] >= 5000
    assert payload["vertex_count"] == len(payload["vertices"])
    assert payload["face_count"] == len(payload["indices"])
    assert elapsed_s < 1.0


def test_predict_endpoint_batch_contract(client: TestClient, sample_coordinates, sample_time_steps):
    response = client.post(
        "/predict",
        json={
            "coordinates": sample_coordinates,
            "time_steps": sample_time_steps,
            "compute_residual": True,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["num_coordinates"] == len(sample_coordinates)
    assert payload["time_steps"] == sample_time_steps
    assert len(payload["fields"]) == len(sample_time_steps)
    for field in payload["fields"]:
        assert len(field["temperatures_k"]) == len(sample_coordinates)
        assert field["min_temp_k"] <= field["max_temp_k"]
    assert payload["inference_time_ms"] >= 0.0
    assert payload["pde_residual"] is not None and payload["pde_residual"] >= 0.0


def test_predict_endpoint_rejects_negative_time_step(client: TestClient, sample_coordinates):
    response = client.post(
        "/predict",
        json={"coordinates": sample_coordinates, "time_steps": [-1.0]},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "ValidationError"


def test_predict_status_endpoint(client: TestClient):
    response = client.get("/predict/status")
    assert response.status_code == 200
    payload = response.json()
    assert "model_version" in payload
    assert "hyperparameters" in payload
