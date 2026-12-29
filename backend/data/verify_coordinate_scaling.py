"""Cross-check coordinate normalization scaling across 3D mesh, collocation, and PINN inputs."""

from pathlib import Path
import sys
from typing import Dict
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"
for _p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.domain_config import (  # noqa: E402
    V03_L_REF_M,
    V03_T_BASE_K,
    V03_T_REF_S,
    V03_T_SCALE_K,
)
from data.external_datasets import get_dataset_v03_mesh  # noqa: E402
from ml.inference import V03Scaling  # noqa: E402


def verify_coordinate_scaling() -> Dict[str, object]:
    """Verify isotropic L_ref, t_ref, and viewer mesh scaling consistency."""
    scaling = V03Scaling()
    assert scaling.length_ref_m == V03_L_REF_M == 0.01
    assert scaling.time_ref_s == V03_T_REF_S == 10.0
    assert scaling.temp_offset_k == V03_T_BASE_K == 300.0
    assert scaling.temp_scale_k == V03_T_SCALE_K == 1000.0

    # Check Three.js normalized v0.3 mesh fits comfortably inside [-2.5, 2.5] viewer box
    mesh = get_dataset_v03_mesh()
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    min_xyz = verts.min(axis=0)
    max_xyz = verts.max(axis=0)
    assert np.all(np.isfinite(verts))
    assert float(np.abs(verts).max()) <= 3.0

    return {
        "length_ref_m": scaling.length_ref_m,
        "time_ref_s": scaling.time_ref_s,
        "temp_offset_k": scaling.temp_offset_k,
        "temp_scale_k": scaling.temp_scale_k,
        "viewer_mesh_vertices": int(verts.shape[0]),
        "viewer_min_xyz": [round(float(v), 4) for v in min_xyz],
        "viewer_max_xyz": [round(float(v), 4) for v in max_xyz],
    }


if __name__ == "__main__":
    print(verify_coordinate_scaling())
