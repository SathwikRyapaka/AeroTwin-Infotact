"""Configuration loader and Pydantic validation for PINN training hyperparameters."""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
from pydantic import BaseModel, Field

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "hyperparameters.json"


class LossWeights(BaseModel):
    """Relative weights for composite PINN physics and data loss terms."""

    pde: float = Field(default=1.0, ge=0.0, description="PDE residual loss weight")
    boundary: float = Field(default=1.0, ge=0.0, description="Boundary condition loss weight")
    initial: float = Field(default=1.0, ge=0.0, description="Initial condition loss weight")
    data: float = Field(default=5.0, ge=0.0, description="Sparse sensor data loss weight")


class HyperparameterConfig(BaseModel):
    """Validated hyperparameter configuration for PINN training and inference."""

    lr: float = Field(default=1e-3, gt=0.0, description="Optimizer learning rate")
    epochs: int = Field(default=2000, ge=1, description="Number of training epochs")
    batch_size: int = Field(default=512, ge=1, description="Collocation/data mini-batch size")
    hidden_dim: int = Field(default=64, ge=4, description="Width of hidden MLP layers")
    num_hidden_layers: int = Field(default=4, ge=1, description="Number of hidden MLP layers")
    activation: str = Field(default="tanh", description="Smooth activation ('tanh' or 'sin')")
    loss_weights: LossWeights = Field(default_factory=LossWeights)
    device: str = Field(default="auto", description="Target device ('auto', 'cpu', or 'cuda')")
    seed: int = Field(default=42, ge=0, description="Random seed for reproducibility")


def _deep_merge(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _env_overrides() -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    if os.getenv("AEROTWIN_LR"):
        overrides["lr"] = float(os.environ["AEROTWIN_LR"])
    if os.getenv("AEROTWIN_EPOCHS"):
        overrides["epochs"] = int(os.environ["AEROTWIN_EPOCHS"])
    if os.getenv("AEROTWIN_BATCH_SIZE"):
        overrides["batch_size"] = int(os.environ["AEROTWIN_BATCH_SIZE"])
    if os.getenv("AEROTWIN_ACTIVATION"):
        overrides["activation"] = os.environ["AEROTWIN_ACTIVATION"]
    if os.getenv("AEROTWIN_DEVICE"):
        overrides["device"] = os.environ["AEROTWIN_DEVICE"]

    lw_overrides: Dict[str, float] = {}
    for key, env_name in (
        ("pde", "AEROTWIN_LOSS_PDE"),
        ("boundary", "AEROTWIN_LOSS_BOUNDARY"),
        ("initial", "AEROTWIN_LOSS_INITIAL"),
        ("data", "AEROTWIN_LOSS_DATA"),
    ):
        if os.getenv(env_name):
            lw_overrides[key] = float(os.environ[env_name])
    if lw_overrides:
        overrides["loss_weights"] = lw_overrides
    return overrides


def load_hyperparameters(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> HyperparameterConfig:
    """Load hyperparameters from JSON, apply env vars and explicit overrides, and validate."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Hyperparameter config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw_data = json.load(handle)

    merged = _deep_merge(raw_data, _env_overrides())
    if overrides:
        merged = _deep_merge(merged, overrides)

    return HyperparameterConfig(**merged)
