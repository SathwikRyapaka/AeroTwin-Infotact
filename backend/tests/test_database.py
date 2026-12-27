"""Unit and API tests for Supabase / SQLAlchemy database persistence."""

from fastapi.testclient import TestClient


def test_database_status_endpoint(client: TestClient):
    resp = client.get("/db/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["connected"] is True
    assert body["backend"] in {"sqlite_fallback", "supabase_postgres"}


def test_create_and_list_simulation_runs(client: TestClient):
    payload = {
        "project_name": "Inconel 718 HPT Blade (v0.3)",
        "mesh_source": "dataset_v03",
        "inlet_temp_k": 1250.0,
        "conductivity": 11.4,
        "time_sec": 5.0,
        "min_temp_k": 310.0,
        "max_temp_k": 1160.0,
        "pde_residual": 0.0042,
        "inference_time_ms": 12.5,
    }
    create_resp = client.post("/db/simulations", json=payload)
    assert create_resp.status_code == 200
    created = create_resp.json()
    assert created["id"] >= 1
    assert created["mesh_source"] == "dataset_v03"

    list_resp = client.get("/db/simulations?limit=5")
    assert list_resp.status_code == 200
    assert any(r["id"] == created["id"] for r in list_resp.json()["simulations"])


def test_create_and_list_dataset_uploads(client: TestClient):
    payload = {
        "name": "sensors_30_noise02K.csv",
        "source_type": "dataset_v03",
        "row_count": 600,
        "missing_count": 0,
        "columns": ["sensor_id", "x", "y", "z", "t", "T_measured"],
    }
    create_resp = client.post("/db/datasets", json=payload)
    assert create_resp.status_code == 200
    created = create_resp.json()
    assert created["name"] == "sensors_30_noise02K.csv"

    list_resp = client.get("/db/datasets?limit=5")
    assert list_resp.status_code == 200
    assert any(r["id"] == created["id"] for r in list_resp.json()["datasets"])
