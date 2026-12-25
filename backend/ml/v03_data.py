from pathlib import Path
import pandas as pd
import torch

L_REF = 0.01
T_REF = 10.0
T_BASE = 300.0
T_SCALE = 1000.0

RHO = 8190.0
K0_REF = 11.4
K1_REF = 0.016
CP0_REF = 435.0
CP1_REF = 0.20

def to_star_coords(xyz_m: torch.Tensor, t_s: torch.Tensor) -> torch.Tensor:
    return torch.cat([xyz_m / L_REF, t_s / T_REF], dim=-1)

def to_star_temp(t_k: torch.Tensor) -> torch.Tensor:
    return (t_k - T_BASE) / T_SCALE

def to_kelvin(t_star: torch.Tensor) -> torch.Tensor:
    return T_BASE + T_SCALE * t_star

def load_v03_bundle(data_dir: str, sensor_file: str = "sensors_30_noise02K.csv"):
    d = Path(data_dir)
    return {
        "coll": pd.read_csv(d / "collocation_points.csv"),
        "surf": pd.read_csv(d / "surface_points.csv"),
        "ic": pd.read_csv(d / "initial_condition_points.csv"),
        "sens": pd.read_csv(d / sensor_file),
        "val": pd.read_csv(d / "validation_nodes.csv"),
    }
