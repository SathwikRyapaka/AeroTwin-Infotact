"""Focused tests for isolated AeroTwin dataset v0.3 loader."""

import os
from pathlib import Path

import pytest
import torch

from backend.data.dataset_loader_v03 import (
    load_v03_config,
    load_v03_surface_mask,
    load_v03_training_datasets,
    load_v03_validation_dataset,
)


def _resolve_v03_root() -> Path:
    env_dir = os.environ.get("AEROTWIN_V03_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    repo_relative = Path(__file__).resolve().parents[1] / "datasets" / "datasetv03"
    if repo_relative.exists():
        return repo_relative
    return Path(r"C:\Users\Aasis\AeroTwin-data\datasetv03")


V03_ROOT = _resolve_v03_root()


def test_load_v03_config_from_root_and_data_subdir():
    cfg_root = load_v03_config(V03_ROOT)
    cfg_data = load_v03_config(V03_ROOT / "data")

    assert cfg_root["version"] == "0.3"
    assert cfg_root["material"] == {
        "K0": 11.4,
        "K1": 0.016,
        "CP0": 435.0,
        "CP1": 0.2,
        "rho": 8190.0,
    }
    assert cfg_root["scaling"]["L_ref_m"] == 0.01
    assert cfg_root["scaling"]["t_ref_s"] == 10.0
    assert cfg_root["scaling"]["T_ref_K"] == 1000.0
    assert cfg_root["scaling"]["T_offset_K"] == 300.0
    assert cfg_root["material"] == cfg_data["material"]


def test_load_v03_training_datasets_shapes_and_metadata():
    datasets = load_v03_training_datasets(V03_ROOT, sensor_file="sensors_30_noise02K.csv")

    assert set(datasets.keys()) == {"collocation", "surface", "initial", "sensors"}

    assert datasets["collocation"]["inputs"].shape == (30000, 4)
    assert datasets["collocation"]["targets"] is None

    surf = datasets["surface"]
    assert surf["inputs"].shape == (9000, 4)
    assert surf["targets"] is None
    assert surf["normals"].shape == (9000, 3)
    assert surf["h"].shape == (9000, 1)
    assert surf["T_gas"].shape == (9000, 1)
    assert surf["surface_id"].shape == (9000, 1)

    norms = torch.linalg.vector_norm(surf["normals"], ord=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), rtol=1e-4, atol=1e-4)
    assert (surf["h"] >= 0).all()

    assert datasets["initial"]["inputs"].shape == (5000, 4)
    assert datasets["initial"]["targets"].shape == (5000, 1)
    assert torch.allclose(datasets["initial"]["targets"], torch.full((5000, 1), 300.0))

    sens = datasets["sensors"]
    assert sens["inputs"].shape == (600, 4)
    assert sens["targets"].shape == (600, 1)
    assert sens["sensor_id"].shape == (600, 1)
    assert sens["on_surface"].shape == (600, 1)
    assert sens["sensor_id"].unique().numel() == 30


@pytest.mark.parametrize(
    "sensor_file,expected_rows",
    [
        ("sensors_05_noise00K.csv", 100),
        ("sensors_10_noise02K.csv", 200),
        ("sensors_30_noise02K.csv", 600),
        ("sensors_60_noise10K.csv", 1200),
    ],
)
def test_sensor_file_selector(sensor_file, expected_rows):
    datasets = load_v03_training_datasets(V03_ROOT, sensor_file=sensor_file)
    assert datasets["sensors"]["inputs"].shape == (expected_rows, 4)


def test_validation_loaded_separately_and_surface_mask():
    val = load_v03_validation_dataset(V03_ROOT)
    assert val["inputs"].shape == (280544, 4)
    assert val["targets"].shape == (280544, 1)

    # Known slight undershoot strictly at t=1 s is preserved untouched.
    assert int((val["targets"] < 300.0).sum().item()) == 495

    mask = load_v03_surface_mask(V03_ROOT, val["inputs"])
    assert mask is not None
    assert mask.dtype == torch.bool
    assert mask.shape == (280544,)
    assert int(mask.sum().item()) == 10932 * 11


def test_invalid_data_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_v03_config(tmp_path)


def test_bad_normal_rejected(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"version":"0.3","material":{"K0":11.4,"K1":0.016,"CP0":435,"CP1":0.2,"rho":8190},'
        '"scaling":{"L_ref_m":0.01,"t_ref_s":10,"T":"(T-300)/1000"}}',
        encoding="utf-8",
    )
    (tmp_path / "collocation_points.csv").write_text("x,y,z,t\n0.01,0.0,0.01,1.0\n", encoding="utf-8")
    (tmp_path / "initial_condition_points.csv").write_text("x,y,z,t,T\n0.01,0.0,0.01,0.0,300.0\n", encoding="utf-8")
    (tmp_path / "sensors_30_noise02K.csv").write_text(
        "sensor_id,x,y,z,t,T_measured,on_surface\n0,0.01,0.0,0.01,1.0,350.0,0\n",
        encoding="utf-8",
    )
    (tmp_path / "surface_points.csv").write_text(
        "x,y,z,t,nx,ny,nz,h,T_gas,surface_id\n0.01,0.0,0.01,1.0,2.0,0.0,0.0,1000.0,900.0,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-unit normal"):
        load_v03_training_datasets(tmp_path)
