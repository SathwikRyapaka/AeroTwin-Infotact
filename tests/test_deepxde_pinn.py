"""Unit tests for DeepXDE geometry/PDE configuration and native PyTorch comparison."""

import pytest
import torch

from models.deepxde_pinn import (
    DEEPXDE_AVAILABLE,
    DeepXDEConfig,
    build_deepxde_geometry,
    compare_with_native_pytorch,
    load_deepxde_config,
    make_heat_pde,
)


def test_load_deepxde_config_matches_dataset_v02():
    cfg = load_deepxde_config()
    assert cfg.t_bounds == pytest.approx((0.0, 10.0))
    assert cfg.thermal_conductivity_k == pytest.approx(11.4)
    assert cfg.density_rho == pytest.approx(8190.0)
    assert cfg.specific_heat_cp == pytest.approx(435.0)
    expected_alpha = 11.4 / (8190.0 * 435.0)
    assert cfg.alpha == pytest.approx(expected_alpha, rel=1e-6)
    assert cfg.layer_sizes[0] == 4
    assert cfg.layer_sizes[-1] == 1


def test_deepxde_config_validation_rejects_bad_bounds():
    bad_cfg = DeepXDEConfig(t_bounds=(10.0, 0.0))
    with pytest.raises(ValueError, match="t_bounds"):
        bad_cfg.validate()

    bad_alpha = DeepXDEConfig(alpha=-1e-5)
    with pytest.raises(ValueError, match="alpha"):
        bad_alpha.validate()

    bad_layers = DeepXDEConfig(layer_sizes=[3, 16, 1])
    with pytest.raises(ValueError, match="map"):
        bad_layers.validate()


def test_make_heat_pde_validates_alpha():
    with pytest.raises(ValueError, match="positive"):
        make_heat_pde(0.0)
    pde_fn = make_heat_pde(3.2e-6)
    assert callable(pde_fn)


def test_compare_with_native_pytorch_returns_parity_metrics():
    cfg = DeepXDEConfig(layer_sizes=[4, 16, 16, 1], activation="tanh")
    inputs = torch.rand(12, 4, dtype=torch.float32)
    report = compare_with_native_pytorch(inputs, config=cfg)

    assert report["deepxde_available"] == DEEPXDE_AVAILABLE
    assert report["native_pytorch"]["input_shape"] == [12, 4]
    assert report["native_pytorch"]["output_shape"] == [12, 1]
    assert report["native_pytorch"]["parameter_count"] > 0
    assert report["native_pytorch"]["mean_abs_pde_residual"] >= 0.0
    assert report["parity_notes"]["matching_architecture"] is True


def test_build_deepxde_geometry_behavior():
    cfg = DeepXDEConfig()
    if DEEPXDE_AVAILABLE:
        spatial, time_dom, geomtime = build_deepxde_geometry(cfg)
        assert spatial is not None
        assert time_dom is not None
        assert geomtime is not None
    else:
        with pytest.raises(ImportError, match="DeepXDE is not installed"):
            build_deepxde_geometry(cfg)
