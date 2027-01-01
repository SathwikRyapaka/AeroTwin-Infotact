"""Registry and loaders for the 4 external AeroTwin datasets."""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXTERNAL_DIR = _REPO_ROOT / "datasets" / "external"


_V03_DIR = _REPO_ROOT / "datasets" / "datasetv03" / "data"
_V03_CACHE: Dict[str, Any] = {}


EXTERNAL_DATASET_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "dataset_v03_fem",
        "name": "AeroTwin Dataset v0.3 (Nonlinear Inconel 718 FEM)",
        "category": "Temperature-Dependent 3D Blade FEM & PINN Benchmark",
        "platform": "AeroTwin Data & Physics Team (v0.3)",
        "url": "https://github.com/SathwikRyapaka/AeroTwin-Infotact",
        "license": "Project Internal / Open Science",
        "geometry_type": "3D NACA 4420-like Blade (10,932 surface verts, 25.5k FEM nodes)",
        "primary_file": "datasets/datasetv03/data/sensors_30_noise02K.csv",
        "role_in_aerotwin": "Primary v0.3 benchmark with k(T), cp(T), Robin convection BCs, 30 sensors (2 K noise), and 21 Kelvin viewer frames.",
    },
    {
        "id": "nasa_eee_geometry",
        "name": "NASA EEE Combustor & Turbine Geometry, Grid & BCs",
        "category": "Turbine Geometry & Boundary Conditions",
        "platform": "NASA Open Data / nasa/turbo-design",
        "url": "https://data.nasa.gov/dataset/geometry-grid-and-boundary-condition-data-for-eee-combustor-and-turbine",
        "license": "NASA Open Data",
        "geometry_type": "3D High-Pressure Turbine (EEE-HPT)",
        "primary_file": "datasets/external/nasa_eee_hpt/nasa_eee_rotor1_coords.csv",
        "role_in_aerotwin": "Provides real 3D Rotor-1 airfoil cross-sections (hub, midspan, shroud) and hub/shroud boundary contours.",
    },
    {
        "id": "sissa_unsteady_heat",
        "name": "SISSA mathLab Unsteady Heat Transfer (FEM2D)",
        "category": "Unsteady Heat Transfer Learning",
        "platform": "Hugging Face (SISSAmathLab/unsteady-heat)",
        "url": "https://huggingface.co/datasets/SISSAmathLab/unsteady-heat",
        "license": "Open Science",
        "geometry_type": "2D Triangular FEM Mesh (441 nodes, 800 triangles)",
        "primary_file": "datasets/external/sissa_unsteady_heat/sissa_unsteady_heat_samples.csv",
        "role_in_aerotwin": "Provides time-dependent FEM temperature snapshots converted into (x, y, z, t, T) PINN training/validation samples.",
    },
    {
        "id": "nasa_eee_cfd",
        "name": "NASA EEE Two-Stage High-Pressure Turbine CFD Results",
        "category": "CFD Validation & Stage Telemetry",
        "platform": "NASA Open Data / nasa/turbo-design",
        "url": "https://data.nasa.gov/dataset/eee-2-stage-hpt-cfd-tecplot-results",
        "license": "NASA Open Data",
        "geometry_type": "Two-Stage High-Pressure Turbine (Stator1-Rotor1-Stator2-Rotor2)",
        "primary_file": "datasets/external/nasa_eee_hpt/eee_results.json",
        "role_in_aerotwin": "Provides real two-stage HPT aerothermal CFD stage metrics for boundary & validation benchmarking.",
    },
    {
        "id": "agentfem_transient_heat",
        "name": "AgentFEM Controlled Transient Heat Dataset",
        "category": "Controlled Transient Heat & Hotspot Forecasting",
        "platform": "Hugging Face (HaomingLuo/AgentFEM-Controlled-Transient-Heat)",
        "url": "https://huggingface.co/datasets/HaomingLuo/AgentFEM-Controlled-Transient-Heat",
        "license": "CC BY 4.0",
        "geometry_type": "2D Controlled Thermal Plate (36 x 24 mesh, 61 time steps 0-600s)",
        "primary_file": "datasets/external/agentfem_transient_heat/config.json",
        "role_in_aerotwin": "Provides 64 parameter combinations (192 trajectories) for hotspot detection and parameter estimation tests.",
    },
]


def list_external_datasets() -> List[Dict[str, Any]]:
    """Return catalog entries enriched with local availability and record counts."""
    items: List[Dict[str, Any]] = []
    summary_path = _EXTERNAL_DIR / "ingestion_summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )

    for entry in EXTERNAL_DATASET_CATALOG:
        file_path = _REPO_ROOT / entry["primary_file"]
        enriched = dict(entry)
        enriched["available_locally"] = file_path.exists()
        if entry["id"] in ("nasa_eee_geometry", "nasa_eee_cfd"):
            enriched["metrics"] = summary.get("nasa_eee_hpt", {})
        else:
            enriched["metrics"] = summary.get(entry["id"], {})
        items.append(enriched)
    return items


def get_dataset_preview(dataset_id: str, limit: int = 8) -> Dict[str, Any]:
    """Return real parsed sample records or metadata for an external dataset."""
    matches = [d for d in EXTERNAL_DATASET_CATALOG if d["id"] == dataset_id]
    if not matches:
        raise KeyError(f"Unknown external dataset: {dataset_id}")

    entry = matches[0]
    file_path = _REPO_ROOT / entry["primary_file"]
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found locally: {file_path}")

    if file_path.suffix == ".csv":
        with file_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        return {"id": dataset_id, "total_rows": len(rows), "sample": rows[:limit]}

    data = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        keys = list(data.keys())[:limit]
        return {"id": dataset_id, "keys": keys, "sample": {k: data[k] for k in keys if not isinstance(data[k], list)}}
    return {"id": dataset_id, "total_items": len(data), "sample": data[:limit]}


def get_nasa_eee_rotor1_mesh(points_per_section: int = 64) -> Dict[str, List]:
    """Build a 3D triangulated surface mesh from NASA EEE Rotor-1 cross-sections."""
    nasa_dir = _EXTERNAL_DIR / "nasa_eee_hpt"
    section_files = [nasa_dir / "rotor1_1.csv", nasa_dir / "rotor1_3.csv", nasa_dir / "rotor1_5.csv"]
    sections: List[np.ndarray] = []

    for fpath in section_files:
        if not fpath.exists():
            raise FileNotFoundError(f"NASA EEE Rotor-1 CSV missing: {fpath}")
        pts = []
        with fpath.open("r", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader, None)
            for row in reader:
                if len(row) >= 3:
                    try:
                        pts.append([float(row[0]), float(row[1]), float(row[2])])
                    except ValueError:
                        continue
        arr = np.asarray(pts, dtype=np.float64)
        idx = np.linspace(0, len(arr) - 1, points_per_section, dtype=int)
        sections.append(arr[idx])

    stacked = np.vstack(sections)
    center = stacked.mean(axis=0)
    scale = max(float(np.ptp(stacked, axis=0).max()), 1e-6) / 4.0

    # Map NASA (axial, radial, theta) into AeroTwin viewer (x, y_span, z)
    vertices: List[List[float]] = []
    for sec in sections:
        normed = (sec - center) / scale
        for px, py, pz in normed:
            vertices.append([round(float(px), 6), round(float(py), 6), round(float(pz), 6)])

    indices: List[List[int]] = []
    n_sec = len(sections)
    for i in range(n_sec - 1):
        for j in range(points_per_section - 1):
            a = i * points_per_section + j
            b = a + 1
            c = (i + 1) * points_per_section + j
            d = c + 1
            indices.append([a, c, b])
            indices.append([b, c, d])

    return {"vertices": vertices, "indices": indices}


def _load_v03_viewer_json() -> Dict[str, Any]:
    if "viewer" not in _V03_CACHE:
        viewer_path = _V03_DIR / "mesh_surface_viewer.json"
        if not viewer_path.exists():
            raise FileNotFoundError(f"Dataset v0.3 viewer mesh missing: {viewer_path}")
        _V03_CACHE["viewer"] = json.loads(viewer_path.read_text(encoding="utf-8"))
    return _V03_CACHE["viewer"]


def get_dataset_v03_mesh() -> Dict[str, List]:
    """Serve normalized 3D surface vertices and triangle faces from Dataset v0.3 FEM."""
    if "mesh" in _V03_CACHE:
        return _V03_CACHE["mesh"]

    raw = _load_v03_viewer_json()
    verts = np.asarray(raw["vertices"], dtype=np.float64)
    # Map (x_chord, y_thick, z_span) -> Three.js (x, y_span, z_thick) centered & scaled
    reordered = verts[:, [0, 2, 1]]
    center = reordered.mean(axis=0)
    scale = max(float(np.ptp(reordered, axis=0).max()), 1e-6) / 3.6
    normed = (reordered - center) / scale

    vertices = [
        [round(float(px), 6), round(float(py), 6), round(float(pz), 6)]
        for px, py, pz in normed
    ]
    indices = raw["faces"]
    _V03_CACHE["mesh"] = {"vertices": vertices, "indices": indices}
    return _V03_CACHE["mesh"]


def get_dataset_v03_frames() -> Dict[str, Any]:
    """Return Dataset v0.3 FEM Kelvin temperature frames across 21 time steps (0..10s)."""
    if "frames_resp" in _V03_CACHE:
        return _V03_CACHE["frames_resp"]
    raw = _load_v03_viewer_json()
    temps = [[round(float(val), 2) for val in frame] for frame in raw["T"]]
    min_k = min(min(frame) for frame in temps)
    max_k = max(max(frame) for frame in temps)
    _V03_CACHE["frames_resp"] = {
        "units": raw.get("units", "metres"),
        "times": raw["times"],
        "frames": temps,
        "min_temp_k": float(min_k),
        "max_temp_k": float(max_k),
        "vertex_count": len(raw["vertices"]),
    }
    return _V03_CACHE["frames_resp"]
