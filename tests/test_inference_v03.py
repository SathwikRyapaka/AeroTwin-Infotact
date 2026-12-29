"""Unit tests for v0.3 PINNPredictor inference wrapper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from backend.ml.inference import PINNPredictor, ResidualMLP, V03Scaling
from models.pinn_model import PINN

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_checkpoint(tmp_path, *, with_meta: bool = True, nan_weights: bool = False):
    model = ResidualMLP(in_features=4, out_features=1, hidden_dim=16, num_layers=2)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    if nan_weights:
        with torch.no_grad():
            next(model.parameters()).fill_(float("nan"))

    ckpt_path = tmp_path / "ckpt_v03.pt"
    payload = {"model_state_dict": model.state_dict()}
    if with_meta:
        payload["arch"] = {"in_features": 4, "out_features": 1, "hidden_dim": 16, "num_layers": 2}
        payload["scaling"] = {
            "L_ref_m": 0.01,
            "t_ref_s": 10.0,
            "T_offset_k": 300.0,
            "T_scale_k": 1000.0,
        }
        payload["K0"] = 11.4
        payload["K1"] = 0.016
    torch.save(payload, ckpt_path)
    return ckpt_path


def test_predict_shapes_and_kelvin_offset(tmp_path):
    ckpt = _make_checkpoint(tmp_path)
    predictor = PINNPredictor(ckpt, device="cpu", strict_load=True)

    assert not predictor.model.training
    assert predictor.learned_params() == {"K0": 11.4, "K1": 0.016}

    # Zeroed weights -> T* = 0 -> T_K = 300.0
    out_single = predictor.predict([0.005, 0.005, 0.005], 10.0)
    assert out_single.shape == (1,)
    assert np.allclose(out_single, [300.0])

    coords = np.zeros((5, 3), dtype=np.float64)
    out_batch = predictor.predict(coords, np.linspace(0.0, 10.0, 5), batch_size=2)
    assert out_batch.shape == (5,)
    assert np.allclose(out_batch, 300.0)

    out_torch = predictor.predict(coords, 5.0, return_torch=True)
    assert isinstance(out_torch, torch.Tensor)
    assert out_torch.device.type == "cpu"


def test_rejects_nan_or_inf_inputs(tmp_path):
    ckpt = _make_checkpoint(tmp_path)
    predictor = PINNPredictor(ckpt, device="cpu", strict_load=True)

    bad_coords = np.array([[np.nan, 0.0, 0.0]])
    with pytest.raises(ValueError, match="NaN or inf"):
        predictor.predict(bad_coords, 1.0)

    with pytest.raises(ValueError, match="NaN or inf"):
        predictor.predict([[0.0, 0.0, 0.0]], np.inf)


def test_rejects_non_finite_model_output(tmp_path):
    ckpt = _make_checkpoint(tmp_path, nan_weights=True)
    predictor = PINNPredictor(ckpt, device="cpu", strict_load=True)

    with pytest.raises(FloatingPointError, match="NaN or inf"):
        predictor.predict([[0.001, 0.001, 0.001]], 1.0)


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PINNPredictor(tmp_path / "does_not_exist.pt", device="cpu")


def test_loads_actual_pinn_training_checkpoint_and_matches_predictions(tmp_path):
    torch.manual_seed(123)
    model_config = {
        "in_features": 4,
        "hidden_dim": 24,
        "num_hidden_layers": 3,
        "out_features": 1,
        "activation": "tanh",
    }
    model = PINN(**model_config)
    model.eval()

    ckpt_path = tmp_path / "pinn_v03_model.pt"
    torch.save(
        {
            "schema_version": "pinn-v0.3",
            "mode": "inverse",
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "scaling": {
                "L_ref_m": 0.02,
                "t_ref_s": 5.0,
                "T_offset_K": 320.0,
                "T_ref_K": 800.0,
            },
            "k0_hat": 12.75,
            "k1_hat": 0.019,
        },
        ckpt_path,
    )

    predictor = PINNPredictor(ckpt_path, device="cpu")
    assert isinstance(predictor.model, PINN)
    assert predictor.scaling == V03Scaling(
        length_ref_m=0.02,
        time_ref_s=5.0,
        temp_offset_k=320.0,
        temp_scale_k=800.0,
    )
    assert predictor.learned_params() == {"K0": 12.75, "K1": 0.019}

    coords = np.array(
        [[0.01, 0.002, 0.04], [0.03, -0.001, 0.08], [0.005, 0.0, 0.01]],
        dtype=np.float32,
    )
    times = np.array([0.5, 2.5, 5.0], dtype=np.float32)

    inputs_star = torch.cat(
        [
            torch.from_numpy(coords) / 0.02,
            torch.from_numpy(times).unsqueeze(1) / 5.0,
        ],
        dim=1,
    )
    with torch.inference_mode():
        expected_k = (model(inputs_star).squeeze(1) * 800.0 + 320.0).numpy()

    actual_k = predictor.predict(coords, times, batch_size=2)
    assert np.isfinite(actual_k).all()
    assert np.allclose(actual_k, expected_k, rtol=1e-6, atol=1e-5)


def test_rejects_incompatible_checkpoints_by_default(tmp_path):
    pinn = PINN(in_features=4, hidden_dim=16, num_hidden_layers=2, out_features=1, activation="tanh")

    # 1. Explicit wrong architecture passed to strict default load.
    ckpt_good = tmp_path / "good.pt"
    torch.save(
        {
            "model_config": {
                "in_features": 4,
                "hidden_dim": 16,
                "num_hidden_layers": 2,
                "out_features": 1,
                "activation": "tanh",
            },
            "model_state_dict": pinn.state_dict(),
        },
        ckpt_good,
    )
    with pytest.raises(RuntimeError):
        PINNPredictor(ckpt_good, model=ResidualMLP(hidden_dim=16, num_layers=2), device="cpu")

    # 2. Mismatched network.* checkpoint without model_config metadata.
    ckpt_no_cfg = tmp_path / "no_cfg.pt"
    torch.save({"model_state_dict": pinn.state_dict()}, ckpt_no_cfg)
    with pytest.raises(ValueError, match="missing 'model_config'"):
        PINNPredictor(ckpt_no_cfg, device="cpu")

    # 3. Missing state_dict payload.
    ckpt_empty = tmp_path / "empty.pt"
    torch.save({"schema_version": "pinn-v0.3", "k0_hat": 11.4}, ckpt_empty)
    with pytest.raises(ValueError, match="does not contain a valid"):
        PINNPredictor(ckpt_empty, device="cpu")

    # 4. Non-positive scaling metadata.
    ckpt_bad_scale = tmp_path / "bad_scale.pt"
    torch.save(
        {
            "model_config": {
                "in_features": 4,
                "hidden_dim": 16,
                "num_hidden_layers": 2,
                "out_features": 1,
                "activation": "tanh",
            },
            "model_state_dict": pinn.state_dict(),
            "scaling": {"L_ref_m": -0.01, "t_ref_s": 10.0, "T_offset_K": 300.0, "T_ref_K": 1000.0},
        },
        ckpt_bad_scale,
    )
    with pytest.raises(ValueError, match="Invalid scaling value"):
        PINNPredictor(ckpt_bad_scale, device="cpu")


@pytest.mark.parametrize(
    "rel_path,expected_k0,expected_k1",
    [
        ("results/pinn_v03_lbfgs/pinn_v03_model.pt", 11.399999618530273, 0.01600000075995922),
        ("results/pinn_v03_inverse_conv/inverse_model.pt", 15.4534273147583, 0.018216587603092194),
    ],
)
def test_loads_existing_v03_checkpoint_formats(rel_path, expected_k0, expected_k1):
    ckpt_path = PROJECT_ROOT / rel_path
    if not ckpt_path.exists():
        pytest.skip(f"Existing checkpoint not present: {ckpt_path}")

    predictor = PINNPredictor(ckpt_path, device="cpu")
    assert isinstance(predictor.model, PINN)
    assert predictor.scaling.length_ref_m == pytest.approx(0.01)
    assert predictor.scaling.time_ref_s == pytest.approx(10.0)
    assert predictor.scaling.temp_offset_k == pytest.approx(300.0)
    assert predictor.scaling.temp_scale_k == pytest.approx(1000.0)

    params = predictor.learned_params()
    assert params["K0"] == pytest.approx(expected_k0, rel=1e-6)
    assert params["K1"] == pytest.approx(expected_k1, rel=1e-6)

    coords = np.array([[0.01, 0.001, 0.05], [0.02, -0.001, 0.06]], dtype=np.float32)
    preds = predictor.predict(coords, np.array([1.0, 5.0], dtype=np.float32))
    assert preds.shape == (2,)
    assert np.isfinite(preds).all()

