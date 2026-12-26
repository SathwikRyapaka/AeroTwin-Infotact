"""Package Dataset v0.3 into clean, reproducible .pt and .npz tensor bundles."""

from pathlib import Path
import sys
from typing import Dict, Optional, Union
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"
for _p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.dataset_loader import load_v03_training_datasets, load_v03_validation_dataset  # noqa: E402


def package_v03_bundles(
    data_dir: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    sensor_file: str = "sensors_30_noise02K.csv",
) -> Dict[str, Path]:
    """Export Dataset v0.3 training & validation splits into .pt and .npz bundles."""
    out_dir = Path(output_dir) if output_dir is not None else _REPO_ROOT / "datasets" / "bundles"
    out_dir.mkdir(parents=True, exist_ok=True)

    train = load_v03_training_datasets(data_dir=data_dir, sensor_file=sensor_file)
    val = load_v03_validation_dataset(data_dir=data_dir)

    pt_payload = {
        "version": "0.3",
        "sensor_file": sensor_file,
        "collocation_inputs": train["collocation"]["inputs"],
        "surface_inputs": train["surface"]["inputs"],
        "surface_normals": train["surface"]["normals"],
        "surface_h": train["surface"]["h"],
        "surface_t_gas": train["surface"]["T_gas"],
        "ic_inputs": train["initial"]["inputs"],
        "ic_targets": train["initial"]["targets"],
        "sensor_inputs": train["sensors"]["inputs"],
        "sensor_targets": train["sensors"]["targets"],
        "val_inputs": val["inputs"],
        "val_targets": val["targets"],
    }

    pt_path = out_dir / "v03_training_bundle.pt"
    torch.save(pt_payload, pt_path)

    npz_path = out_dir / "v03_training_bundle.npz"
    np.savez_compressed(
        npz_path,
        collocation_inputs=pt_payload["collocation_inputs"].numpy(),
        surface_inputs=pt_payload["surface_inputs"].numpy(),
        surface_normals=pt_payload["surface_normals"].numpy(),
        surface_h=pt_payload["surface_h"].numpy(),
        surface_t_gas=pt_payload["surface_t_gas"].numpy(),
        ic_inputs=pt_payload["ic_inputs"].numpy(),
        ic_targets=pt_payload["ic_targets"].numpy(),
        sensor_inputs=pt_payload["sensor_inputs"].numpy(),
        sensor_targets=pt_payload["sensor_targets"].numpy(),
        val_inputs=pt_payload["val_inputs"].numpy(),
        val_targets=pt_payload["val_targets"].numpy(),
    )

    return {"pt": pt_path, "npz": npz_path}


if __name__ == "__main__":
    paths = package_v03_bundles()
    print(f"Packaged .pt bundle:  {paths['pt']}")
    print(f"Packaged .npz bundle: {paths['npz']}")
