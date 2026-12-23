"""Simple viewer dashboard showing masked stream, FPS, latency, and state."""

import threading
import time
from typing import Optional
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

from privacy_cam.ipc import MaskedPacket


class DashboardState:
    """Thread-safe holder for the latest masked frame and telemetry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._fps: float = 0.0
        self._latency_ms: float = 0.0
        self._mask_count: int = 0
        self._fail_closed: bool = False
        self._fail_reason: Optional[str] = None
        self._last_ts_ns: Optional[int] = None

    def update(self, pkt: MaskedPacket) -> None:
        with self._lock:
            self._latest_jpeg = pkt.jpeg_bytes
            self._latency_ms = pkt.latency_ms
            self._mask_count = pkt.mask_count
            self._fail_closed = pkt.fail_closed
            self._fail_reason = pkt.fail_reason
            if self._last_ts_ns is not None and pkt.timestamp_ns > self._last_ts_ns:
                dt_s = (pkt.timestamp_ns - self._last_ts_ns) / 1e9
                if dt_s > 0:
                    self._fps = round(1.0 / dt_s, 1)
            self._last_ts_ns = pkt.timestamp_ns

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "fps": self._fps,
                "latency_ms": round(self._latency_ms, 2),
                "mask_count": self._mask_count,
                "fail_closed": self._fail_closed,
                "fail_reason": self._fail_reason,
                "state": "FAIL_CLOSED" if self._fail_closed else "ACTIVE_MASKING",
            }

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg


_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Privacy-Preserving Smart Camera</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #111; color: #eee; margin: 2rem; }
    .grid { display: grid; grid-template-columns: 2fr 1fr; gap: 1.5rem; max-width: 1100px; }
    img { width: 100%; border: 1px solid #333; border-radius: 6px; background: #000; }
    .card { background: #1b1b1b; padding: 1rem 1.25rem; border-radius: 6px; border: 1px solid #333; }
    .stat { margin: 0.75rem 0; font-size: 1.1rem; }
    .badge { padding: 0.2rem 0.5rem; border-radius: 4px; font-weight: 600; }
    .ok { background: #14532d; color: #bbf7d0; }
    .fail { background: #7f1d1d; color: #fecaca; }
  </style>
</head>
<body>
  <h2>Privacy-Preserving Smart Camera (Masked Stream)</h2>
  <div class="grid">
    <div><img src="/stream" alt="Masked Stream"></div>
    <div class="card">
      <div class="stat">State: <span id="state" class="badge ok">ACTIVE_MASKING</span></div>
      <div class="stat">FPS: <strong id="fps">0.0</strong></div>
      <div class="stat">Latency: <strong id="latency">0.0</strong> ms</div>
      <div class="stat">Active Masks: <strong id="masks">0</strong></div>
      <div class="stat">Fail Reason: <strong id="reason">-</strong></div>
    </div>
  </div>
  <script>
    async function poll() {
      try {
        const r = await fetch('/api/status');
        const d = await r.json();
        document.getElementById('fps').textContent = d.fps;
        document.getElementById('latency').textContent = d.latency_ms;
        document.getElementById('masks').textContent = d.mask_count;
        document.getElementById('reason').textContent = d.fail_reason || '-';
        const st = document.getElementById('state');
        st.textContent = d.state;
        st.className = 'badge ' + (d.fail_closed ? 'fail' : 'ok');
      } catch (e) {}
    }
    setInterval(poll, 500);
    poll();
  </script>
</body>
</html>"""


def create_dashboard_app(state: DashboardState) -> FastAPI:
    app = FastAPI(title="Privacy-Preserving Smart Camera Dashboard")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return _HTML

    @app.get("/api/status")
    def status():
        return state.snapshot()

    @app.get("/stream")
    def stream():
        def _gen():
            while True:
                frame = state.latest_jpeg()
                if frame is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                    )
                time.sleep(0.03)

        return StreamingResponse(
            _gen(), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    return app
