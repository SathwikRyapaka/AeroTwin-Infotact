"""Full-stack API latency and gzip payload size check for AeroTwin."""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict
from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"
for _p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.main import app  # noqa: E402


def run_latency_audit() -> Dict[str, Any]:
    """Measure endpoint response latency and gzip-compressed payload sizes."""
    client = TestClient(app)
    endpoints = [
        ("GET", "/health", None),
        ("GET", "/blade/mesh?source=parametric&span_segments=40&chord_segments=48", None),
        ("GET", "/blade/mesh?source=dataset_v03", None),
        ("GET", "/blade/mesh/v03/frames", None),
        (
            "POST",
            "/api/predict",
            {
                "coordinates": [{"x": 0.01, "y": 0.002, "z": 0.02}, {"x": 0.03, "y": 0.004, "z": 0.06}],
                "time_steps": [0.0, 5.0, 10.0],
            },
        ),
        (
            "POST",
            "/api/predict/sequence",
            {
                "coordinates": [{"x": 0.02, "y": 0.002, "z": 0.06}],
                "t_start": 0.0,
                "t_end": 10.0,
                "num_steps": 21,
            },
        ),
    ]

    results = []
    for method, url, payload in endpoints:
        # Warmup once
        if method == "GET":
            client.get(url, headers={"Accept-Encoding": "gzip"})
            t0 = time.perf_counter()
            resp = client.get(url, headers={"Accept-Encoding": "gzip"})
        else:
            client.post(url, json=payload, headers={"Accept-Encoding": "gzip"})
            t0 = time.perf_counter()
            resp = client.post(url, json=payload, headers={"Accept-Encoding": "gzip"})
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        results.append(
            {
                "method": method,
                "endpoint": url,
                "status_code": resp.status_code,
                "latency_ms": elapsed_ms,
                "raw_kb": round(len(resp.content) / 1024.0, 2),
                "content_encoding": resp.headers.get("content-encoding", "identity"),
            }
        )

    out_path = _REPO_ROOT / "results" / "metrics" / "latency_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"endpoints": results}
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_latency_audit(), indent=2))
