"""M4 tests: viewer dashboard endpoints."""

from fastapi.testclient import TestClient
from privacy_cam.dashboard import DashboardState, create_dashboard_app
from privacy_cam.ipc import MaskedPacket


def test_dashboard_status_and_html():
    state = DashboardState()
    state.update(
        MaskedPacket(
            jpeg_bytes=b"\xff\xd8\xff\xd9",
            mask_count=2,
            fail_closed=False,
            fail_reason=None,
            latency_ms=12.5,
            timestamp_ns=1_000_000_000,
            worker_pid=1234,
        )
    )
    app = create_dashboard_app(state)
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "Masked Stream" in r_html.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    data = r_status.json()
    assert data["mask_count"] == 2
    assert data["latency_ms"] == 12.5
    assert data["fail_closed"] is False
    assert data["state"] == "ACTIVE_MASKING"
