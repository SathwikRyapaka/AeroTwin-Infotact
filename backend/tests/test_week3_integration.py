"""Week 3 integration tests: /api/predict, /api/predict/sequence, validation, scaling, and 12 sensors."""

import csv
from pathlib import Path
import sys
from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.verify_coordinate_scaling import verify_coordinate_scaling  # noqa: E402


def test_api_predict_with_cached_pinn_predictor(client: TestClient):
    status = client.get("/api/predict/status")
    assert status.status_code == 200
    assert status.json()["predictor_cached"] is True

    resp = client.post(
        "/api/predict",
        json={
            "coordinates": [
                {"x": 0.01, "y": 0.002, "z": 0.02},
                {"x": 0.03, "y": 0.004, "z": 0.06},
            ],
            "time_steps": [0.0, 5.0, 10.0],
            "compute_residual": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "pinn-v0.3-lbfgs"
    assert body["num_coordinates"] == 2
    assert len(body["fields"]) == 3
    assert len(body["fields"][0]["temperatures_k"]) == 2


def test_api_predict_sequence_0_to_10s(client: TestClient):
    resp = client.post(
        "/api/predict/sequence",
        json={
            "coordinates": [{"x": 0.02, "y": 0.002, "z": 0.06}],
            "t_start": 0.0,
            "t_end": 10.0,
            "num_steps": 21,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["time_steps"][0] == 0.0
    assert body["time_steps"][-1] == 10.0
    assert len(body["fields"]) == 21


def test_api_predict_rejects_out_of_bounds_and_negative_time(client: TestClient):
    oob = client.post(
        "/api/predict",
        json={
            "coordinates": [{"x": 25.0, "y": 0.0, "z": 0.0}],
            "time_steps": [1.0],
        },
    )
    assert oob.status_code == 422

    neg_t = client.post(
        "/api/predict",
        json={
            "coordinates": [{"x": 0.01, "y": 0.0, "z": 0.05}],
            "time_steps": [-0.5],
        },
    )
    assert neg_t.status_code == 422


def test_coordinate_scaling_and_12_sensor_dataset():
    scaling = verify_coordinate_scaling()
    assert scaling["length_ref_m"] == 0.01
    assert scaling["viewer_mesh_vertices"] == 10932

    sensor_csv = _REPO_ROOT / "datasets" / "datasetv03" / "data" / "sensors_12_noise15K.csv"
    assert sensor_csv.exists()
    with sensor_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 240
    assert len({r["sensor_id"] for r in rows}) == 12


def test_api_inverse_discover_and_cfd_benchmark(client: TestClient):
    inv_resp = client.post("/api/inverse/discover")
    assert inv_resp.status_code == 200
    inv = inv_resp.json()
    assert inv["sensor_validation"]["valid"] is True
    assert inv["within_5pct_tolerance"] is True
    assert inv["discovered"]["alpha_error_pct"] < 5.0
    assert len(inv["trajectory"]) >= 20

    bench_resp = client.get("/api/benchmark/cfd")
    assert bench_resp.status_code == 200
    bench = bench_resp.json()
    assert bench["pinn_inference_2500_pts_ms"] < 50.0
    assert bench["speedup_vs_fem"] > 100.0
