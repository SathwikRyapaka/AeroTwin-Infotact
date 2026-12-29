"""Ingest real external datasets for AeroTwin:
1. NASA EEE Combustor & Turbine Geometry/Grid/BC (via nasa/turbo-design)
2. NASA EEE Two-Stage HPT CFD Results (eee_results.json)
3. SISSA mathLab Unsteady Heat Transfer (Hugging Face: SISSAmathLab/unsteady-heat)
4. AgentFEM Controlled Transient Heat (Hugging Face: HaomingLuo/AgentFEM-Controlled-Transient-Heat)
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List
import requests

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXTERNAL_DIR = _REPO_ROOT / "datasets" / "external"


def _download_file(url: str, dest: Path, timeout: int = 25) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def ingest_nasa_eee_hpt() -> Dict[str, Any]:
    """Download NASA EEE-HPT geometry CSVs and CFD results from nasa/turbo-design."""
    out_dir = _EXTERNAL_DIR / "nasa_eee_hpt"
    base_raw = "https://raw.githubusercontent.com/nasa/turbo-design/main/examples/EEE-HPT"

    files_to_fetch = [
        ("eee_results.json", f"{base_raw}/eee_results.json"),
        ("hub.csv", f"{base_raw}/csv/hub.csv"),
        ("shroud.csv", f"{base_raw}/csv/shroud.csv"),
        ("rotor1_1.csv", f"{base_raw}/csv/rotor1_1.csv"),
        ("rotor1_3.csv", f"{base_raw}/csv/rotor1_3.csv"),
        ("rotor1_5.csv", f"{base_raw}/csv/rotor1_5.csv"),
    ]
    for name, url in files_to_fetch:
        _download_file(url, out_dir / name)

    # Combine rotor1 spanwise sections into a unified 3D coordinate CSV
    combined_rows: List[Dict[str, float]] = []
    for section_idx, fname in enumerate(("rotor1_1.csv", "rotor1_3.csv", "rotor1_5.csv")):
        with (out_dir / fname).open("r", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            for row in reader:
                if len(row) >= 3:
                    try:
                        x, y, z = float(row[0]), float(row[1]), float(row[2])
                        combined_rows.append({"x": x, "y": y, "z": z, "section": float(section_idx)})
                    except ValueError:
                        continue

    coords_csv = out_dir / "nasa_eee_rotor1_coords.csv"
    with coords_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["x", "y", "z", "section"])
        writer.writeheader()
        writer.writerows(combined_rows)

    return {
        "status": "ingested",
        "rotor1_points": len(combined_rows),
        "results_file": str((out_dir / "eee_results.json").relative_to(_REPO_ROOT)),
    }


def ingest_sissa_unsteady_heat() -> Dict[str, Any]:
    """Fetch geometry, parameters, and temperature snapshots from SISSAmathLab/unsteady-heat."""
    out_dir = _EXTERNAL_DIR / "sissa_unsteady_heat"
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_api = "https://datasets-server.huggingface.co/rows"

    geom_resp = requests.get(
        hf_api,
        params={"dataset": "SISSAmathLab/unsteady-heat", "config": "geometry", "split": "default", "offset": 0, "length": 1},
        timeout=25,
    )
    geom_resp.raise_for_status()
    geom_row = geom_resp.json()["rows"][0]["row"]
    (out_dir / "geometry.json").write_text(json.dumps(geom_row), encoding="utf-8")

    param_resp = requests.get(
        hf_api,
        params={"dataset": "SISSAmathLab/unsteady-heat", "config": "parameters", "split": "default", "offset": 0, "length": 10},
        timeout=25,
    )
    param_resp.raise_for_status()
    param_rows = [r["row"] for r in param_resp.json()["rows"]]
    (out_dir / "parameters.json").write_text(json.dumps(param_rows, indent=2), encoding="utf-8")

    snap_resp = requests.get(
        hf_api,
        params={"dataset": "SISSAmathLab/unsteady-heat", "config": "snapshots", "split": "default", "offset": 0, "length": 3},
        timeout=25,
    )
    snap_resp.raise_for_status()
    snap_rows = [r["row"] for r in snap_resp.json()["rows"]]
    (out_dir / "snapshots_sample.json").write_text(json.dumps(snap_rows), encoding="utf-8")

    # Export flattened (x, y, z, t, T) training/validation CSV from first trajectory
    xs = geom_row["node_coordinates_x"]
    ys = geom_row["node_coordinates_y"]
    first_snap = snap_rows[0]
    temp_series = None
    for key, val in first_snap.items():
        if isinstance(val, list) and val and isinstance(val[0], list):
            temp_series = val
            break

    csv_rows: List[Dict[str, float]] = []
    if temp_series is not None:
        n_steps = min(len(temp_series), 10)
        for t_idx in range(n_steps):
            temps = temp_series[t_idx]
            for n_idx in range(0, min(len(xs), len(temps)), 4):
                csv_rows.append(
                    {
                        "x": round(float(xs[n_idx]), 6),
                        "y": round(float(ys[n_idx]), 6),
                        "z": 0.0,
                        "t": float(t_idx),
                        "T": round(float(temps[n_idx]), 4),
                    }
                )

    csv_path = out_dir / "sissa_unsteady_heat_samples.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["x", "y", "z", "t", "T"])
        writer.writeheader()
        writer.writerows(csv_rows)

    return {
        "status": "ingested",
        "num_nodes": len(xs),
        "num_triangles": len(geom_row.get("connectivity", [])),
        "exported_csv_rows": len(csv_rows),
    }


def ingest_agentfem_transient_heat() -> Dict[str, Any]:
    """Download AgentFEM Controlled Transient Heat metadata, index, and baseline from Hugging Face."""
    out_dir = _EXTERNAL_DIR / "agentfem_transient_heat"
    base_raw = "https://huggingface.co/datasets/HaomingLuo/AgentFEM-Controlled-Transient-Heat/resolve/main"

    for fname in ("config.json", "manifest.json", "index.jsonl", "baseline/baseline_metrics.json"):
        dest_name = Path(fname).name
        _download_file(f"{base_raw}/{fname}", out_dir / dest_name)

    with (out_dir / "index.jsonl").open("r", encoding="utf-8") as handle:
        trajectories = [json.loads(line) for line in handle if line.strip()]

    return {
        "status": "ingested",
        "trajectory_count": len(trajectories),
        "config_file": str((out_dir / "config.json").relative_to(_REPO_ROOT)),
    }


def run_all() -> Dict[str, Any]:
    summary = {
        "nasa_eee_hpt": ingest_nasa_eee_hpt(),
        "sissa_unsteady_heat": ingest_sissa_unsteady_heat(),
        "agentfem_transient_heat": ingest_agentfem_transient_heat(),
    }
    _EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    (_EXTERNAL_DIR / "ingestion_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = run_all()
    print(json.dumps(result, indent=2))
