"""Unit tests for v0.3 PINNPredictor inference wrapper."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from backend.ml.inference import PINNPredictor, ResidualMLP, V03Scaling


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
