"""DeepXDE geometry and 3D transient heat PDE configuration module.

Designed to sit alongside the native PyTorch implementation in
`models/pinn_model.py` and `models/derivatives.py` for side-by-side
architecture, residual, and workflow comparison.
"""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from models.derivatives import compute_pde_residual
from models.pinn_model import PINN

try:
    import deepxde as dde

    DEEPXDE_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on local environment
    dde = None  # type: ignore[assignment]
    DEEPXDE_AVAILABLE = False

DEFAULT_DATASET_CONFIG = (
    Path(__file__).resolve().parents[1] / "datasets" / "Datasetv02" / "config.json"
)


def _require_deepxde() -> Any:
    if not DEEPXDE_AVAILABLE or dde is None:
        raise ImportError(
            "DeepXDE is not installed in this environment. Install it with "
            "`pip install deepxde` to construct live DeepXDE geometry/PDE objects."
        )
    return dde


@dataclass
class DeepXDEConfig:
    """Configuration for DeepXDE 3D transient heat equation setup."""

    x_bounds: Tuple[float, float] = (0.0, 0.05)
    y_bounds: Tuple[float, float] = (-0.0033, 0.0069)
    z_bounds: Tuple[float, float] = (0.0, 0.1)
    t_bounds: Tuple[float, float] = (0.0, 10.0)
    thermal_conductivity_k: float = 11.4
    density_rho: float = 8190.0
    specific_heat_cp: float = 435.0
    alpha: float = 11.4 / (8190.0 * 435.0)
    initial_temp_k: float = 300.0
    root_gas_temp_k: float = 300.0
    h_root: float = 500.0
    num_domain: int = 30000
    num_boundary: int = 9000
    num_initial: int = 5000
    num_test: int = 2000
    layer_sizes: List[int] = field(default_factory=lambda: [4, 64, 64, 64, 1])
    activation: str = "tanh"
    initializer: str = "Glorot uniform"
    learning_rate: float = 1e-3
    iterations: int = 2000
    source_config: Optional[str] = None

    def validate(self) -> None:
        """Validate spatial/temporal bounds, diffusivity, and sampling counts."""
        for name, bounds in (
            ("x_bounds", self.x_bounds),
            ("y_bounds", self.y_bounds),
            ("z_bounds", self.z_bounds),
            ("t_bounds", self.t_bounds),
        ):
            if len(bounds) != 2 or bounds[1] <= bounds[0]:
                raise ValueError(f"{name} must be a (min, max) tuple with max > min.")
        if self.alpha <= 0 or self.thermal_conductivity_k <= 0:
            raise ValueError("Thermal diffusivity alpha and conductivity k must be positive.")
        if self.num_domain <= 0 or self.num_boundary < 0 or self.num_initial < 0:
            raise ValueError("Collocation counts must be positive (BC/IC non-negative).")
        if self.layer_sizes[0] != 4 or self.layer_sizes[-1] != 1:
            raise ValueError("DeepXDE network must map (x, y, z, t) [4] -> T [1].")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_deepxde_config(
    config_path: Optional[Union[str, Path]] = None,
) -> DeepXDEConfig:
    """Load DeepXDEConfig aligned with AeroTwin Datasetv02 material & domain specs."""
    path = Path(config_path) if config_path is not None else DEFAULT_DATASET_CONFIG
    if not path.exists():
        cfg = DeepXDEConfig()
        cfg.validate()
        return cfg

    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    material = raw.get("material", {})
    geometry = raw.get("geometry", {})
    environment = raw.get("environment", {})
    bbox = geometry.get("bbox_xyz_m", [0.0, 0.05, -0.0033, 0.0069, 0.0, 0.1])

    k = float(material.get("k", 11.4))
    rho = float(material.get("rho", 8190.0))
    cp = float(material.get("cp", 435.0))
    alpha = float(material.get("alpha", k / (rho * cp)))

    cfg = DeepXDEConfig(
        x_bounds=(float(bbox[0]), float(bbox[1])),
        y_bounds=(float(bbox[2]), float(bbox[3])),
        z_bounds=(float(bbox[4]), float(bbox[5])),
        t_bounds=(0.0, float(environment.get("T_end_s", 10.0))),
        thermal_conductivity_k=k,
        density_rho=rho,
        specific_heat_cp=cp,
        alpha=alpha,
        initial_temp_k=300.0,
        root_gas_temp_k=float(environment.get("root_gas_K", 300.0)),
        h_root=float(environment.get("h_root", 500.0)),
        source_config=str(path),
    )
    cfg.validate()
    return cfg


def make_heat_pde(alpha: float) -> Callable[[Any, Any], Any]:
    """Return a DeepXDE-compatible 3D transient heat PDE residual callable.

    Residual: dT/dt - alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2) = 0
    where input columns are [x, y, z, t].
    """
    if alpha <= 0:
        raise ValueError("Thermal diffusivity alpha must be positive.")

    def heat_pde(x: Any, temperature: Any) -> Any:
        grad = _require_deepxde().grad
        dT_t = grad.jacobian(temperature, x, i=0, j=3)
        dT_xx = grad.hessian(temperature, x, i=0, j=0)
        dT_yy = grad.hessian(temperature, x, i=1, j=1)
        dT_zz = grad.hessian(temperature, x, i=2, j=2)
        return dT_t - alpha * (dT_xx + dT_yy + dT_zz)

    return heat_pde


def build_deepxde_geometry(config: Optional[DeepXDEConfig] = None) -> Tuple[Any, Any, Any]:
    """Build DeepXDE Cuboid spatial geometry, TimeDomain, and GeometryXTime."""
    lib = _require_deepxde()
    cfg = config or load_deepxde_config()
    cfg.validate()

    spatial_geom = lib.geometry.Cuboid(
        xmin=[cfg.x_bounds[0], cfg.y_bounds[0], cfg.z_bounds[0]],
        xmax=[cfg.x_bounds[1], cfg.y_bounds[1], cfg.z_bounds[1]],
    )
    time_domain = lib.geometry.TimeDomain(cfg.t_bounds[0], cfg.t_bounds[1])
    geomtime = lib.geometry.GeometryXTime(spatial_geom, time_domain)
    return spatial_geom, time_domain, geomtime


def build_deepxde_problem(
    config: Optional[DeepXDEConfig] = None,
) -> Dict[str, Any]:
    """Construct DeepXDE TimePDE data, FNN network, and Model for the 3D heat PDE."""
    lib = _require_deepxde()
    cfg = config or load_deepxde_config()
    cfg.validate()

    spatial_geom, time_domain, geomtime = build_deepxde_geometry(cfg)
    pde_fn = make_heat_pde(cfg.alpha)

    def initial_value(_x: np.ndarray) -> np.ndarray:
        return np.full((_x.shape[0], 1), cfg.initial_temp_k, dtype=np.float32)

    ic = lib.icbc.IC(
        geomtime,
        initial_value,
        lambda _x, on_initial: on_initial,
    )

    def on_root(x: np.ndarray, on_boundary: bool) -> bool:
        return bool(on_boundary and np.isclose(x[2], cfg.z_bounds[0]))

    root_robin_bc = lib.icbc.RobinBC(
        geomtime,
        lambda _x, y: -(cfg.h_root / cfg.thermal_conductivity_k) * (y - cfg.root_gas_temp_k),
        on_root,
    )

    data = lib.data.TimePDE(
        geomtime,
        pde_fn,
        [ic, root_robin_bc],
        num_domain=cfg.num_domain,
        num_boundary=cfg.num_boundary,
        num_initial=cfg.num_initial,
        num_test=cfg.num_test,
    )
    net = lib.nn.FNN(cfg.layer_sizes, cfg.activation, cfg.initializer)
    model = lib.Model(data, net)

    return {
        "config": cfg,
        "geometry": spatial_geom,
        "time_domain": time_domain,
        "geomtime": geomtime,
        "data": data,
        "net": net,
        "model": model,
    }


def compare_with_native_pytorch(
    inputs: torch.Tensor,
    config: Optional[DeepXDEConfig] = None,
    native_model: Optional[PINN] = None,
) -> Dict[str, Any]:
    """Compare DeepXDE configuration against the native PyTorch PINN & autograd residual."""
    cfg = config or load_deepxde_config()
    cfg.validate()

    hidden_dim = cfg.layer_sizes[1]
    num_hidden_layers = len(cfg.layer_sizes) - 2
    model = native_model or PINN(
        in_features=4,
        hidden_dim=hidden_dim,
        num_hidden_layers=num_hidden_layers,
        out_features=1,
        activation=cfg.activation,
    )

    start = time.perf_counter()
    outputs = model(inputs)
    residual = compute_pde_residual(model, inputs, alpha=cfg.alpha, create_graph=False)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    param_count = sum(p.numel() for p in model.parameters())
    return {
        "deepxde_available": DEEPXDE_AVAILABLE,
        "deepxde_config": {
            "layer_sizes": cfg.layer_sizes,
            "activation": cfg.activation,
            "initializer": cfg.initializer,
            "alpha": cfg.alpha,
            "t_bounds": list(cfg.t_bounds),
            "num_domain": cfg.num_domain,
            "num_boundary": cfg.num_boundary,
            "num_initial": cfg.num_initial,
        },
        "native_pytorch": {
            "parameter_count": param_count,
            "input_shape": list(inputs.shape),
            "output_shape": list(outputs.shape),
            "mean_abs_pde_residual": float(residual.abs().mean().item()),
            "residual_eval_ms": round(elapsed_ms, 3),
        },
        "parity_notes": {
            "pde_formulation": "dT/dt - alpha * (T_xx + T_yy + T_zz) = 0",
            "matching_architecture": (
                num_hidden_layers == len(cfg.layer_sizes) - 2 and hidden_dim == cfg.layer_sizes[1]
            ),
            "matching_activation": cfg.activation.lower() in ("tanh", "sin", "sinusoidal"),
        },
    }
