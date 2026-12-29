"""Unit and API tests for Dataset v0.3 and the 4 integrated external datasets."""

import torch
from fastapi.testclient import TestClient

from data.dataset_loader import load_v03_training_datasets
from models.derivatives import compute_v03_pde_residual
from models.pinn_model import PINN


def test_external_datasets_endpoint_lists_all_five(client: TestClient):
    response = client.get("/datasets/external")
    assert response.status_code == 200
    datasets = response.json()["datasets"]
    assert len(datasets) == 5
    ids = {d["id"] for d in datasets}
    assert ids == {
        "dataset_v03_fem",
        "nasa_eee_geometry",
        "sissa_unsteady_heat",
        "nasa_eee_cfd",
        "agentfem_transient_heat",
    }
    assert all(d["available_locally"] is True for d in datasets)


def test_external_dataset_previews(client: TestClient):
    sissa = client.get("/datasets/external/sissa_unsteady_heat/preview?limit=3")
    assert sissa.status_code == 200
    assert sissa.json()["total_rows"] > 0
    assert {"x", "y", "z", "t", "T"}.issubset(sissa.json()["sample"][0].keys())

    nasa_cfd = client.get("/datasets/external/nasa_eee_cfd/preview")
    assert nasa_cfd.status_code == 200
    assert "keys" in nasa_cfd.json()


def test_blade_mesh_nasa_eee_rotor1_source(client: TestClient):
    response = client.get("/blade/mesh?source=nasa_eee_rotor1")
    assert response.status_code == 200
    payload = response.json()
    assert payload["vertex_count"] > 100
    assert payload["face_count"] > 100
    assert len(payload["vertices"][0]) == 3
    assert len(payload["indices"][0]) == 3


def test_blade_mesh_and_frames_dataset_v03(client: TestClient):
    mesh_resp = client.get("/blade/mesh?source=dataset_v03")
    assert mesh_resp.status_code == 200
    mesh = mesh_resp.json()
    assert mesh["vertex_count"] == 10932
    assert mesh["face_count"] == 21860

    frames_resp = client.get("/blade/mesh/v03/frames")
    assert frames_resp.status_code == 200
    frames = frames_resp.json()
    assert len(frames["times"]) == 21
    assert len(frames["frames"]) == 21
    assert frames["vertex_count"] == 10932


def test_v03_loader_and_nonlinear_pde_residual():
    splits = load_v03_training_datasets()
    assert splits["collocation"]["inputs"].shape[1] == 4
    assert splits["surface"]["normals"].shape[1] == 3
    assert splits["sensors"]["targets"].shape[1] == 1

    model = PINN(in_features=4, hidden_dim=16, num_hidden_layers=2, out_features=1)
    sample_inputs = splits["collocation"]["inputs"][:16]
    res = compute_v03_pde_residual(model, sample_inputs, create_graph=False)
    assert res.shape == (16, 1)
    assert torch.isfinite(res).all()
