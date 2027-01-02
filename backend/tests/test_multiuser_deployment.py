"""Multi-user local/LAN deployment and concurrent request tests."""

from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient


def test_lan_cors_allows_local_network_users(client: TestClient):
    resp = client.get(
        "/health",
        headers={"Origin": "http://192.168.1.42:5173"},
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://192.168.1.42:5173"


def test_concurrent_multiuser_requests_succeed(client: TestClient):
    def _worker(idx: int) -> int:
        if idx % 3 == 0:
            r = client.get("/health")
        elif idx % 3 == 1:
            r = client.get("/blade/mesh?source=parametric&span_segments=12&chord_segments=16")
        else:
            r = client.post(
                "/api/predict",
                json={
                    "coordinates": [{"x": 0.02, "y": 0.002, "z": 0.05}],
                    "time_steps": [1.0, 5.0],
                },
            )
        return r.status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(_worker, range(12)))

    assert all(code == 200 for code in statuses)
