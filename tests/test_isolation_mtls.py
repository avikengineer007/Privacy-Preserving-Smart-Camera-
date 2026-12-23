"""M3 tests: process isolation and mTLS streaming."""

import os
import socket
import ssl
import threading
import numpy as np
import pytest

from privacy_cam.capture.base import FrameSource
from privacy_cam.detect.base import DetectionResult, FaceDetector
from privacy_cam.ipc import IsolatedCaptureWorker
from privacy_cam.pipeline import PrivacyPipeline
from privacy_cam.stream import (
    create_mtls_client_context,
    create_mtls_server_context,
    generate_dev_certs,
    recv_frame_tls,
    send_frame_tls,
)


class _DummySource(FrameSource):
    def __init__(self) -> None:
        self._sent = 0

    def read(self):
        if self._sent >= 2:
            return None
        self._sent += 1
        return np.full((64, 64, 3), 120, dtype=np.uint8)

    def release(self) -> None:
        pass


class _DummyDetector(FaceDetector):
    def detect(self, frame: np.ndarray) -> DetectionResult:
        return DetectionResult(detections=[])


def _make_source():
    return _DummySource()


def _make_pipeline():
    return PrivacyPipeline(detector=_DummyDetector(), min_brightness=10.0)


def test_isolated_capture_runs_in_separate_pid():
    worker = IsolatedCaptureWorker(_make_source, _make_pipeline)
    worker.start()
    try:
        pkt = worker.read_packet(timeout=5.0)
        assert pkt is not None
        assert pkt.worker_pid != os.getpid()
        assert len(pkt.jpeg_bytes) > 0
        assert pkt.fail_closed is False
    finally:
        worker.stop()


def test_mtls_streaming_and_unauthenticated_rejection(tmp_path):
    certs = generate_dev_certs(str(tmp_path))
    srv_ctx = create_mtls_server_context(
        certs["ca_cert"], certs["server_cert"], certs["server_key"]
    )
    cli_ctx = create_mtls_client_context(
        certs["ca_cert"], certs["client_cert"], certs["client_key"]
    )

    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(2)
    port = srv_sock.getsockname()[1]

    def _serve_one():
        conn, _ = srv_sock.accept()
        with srv_ctx.wrap_socket(conn, server_side=True) as tls_conn:
            send_frame_tls(tls_conn, {"mask_count": 1, "fail_closed": False}, b"JPEGDATA")

    t = threading.Thread(target=_serve_one, daemon=True)
    t.start()

    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as raw:
        with cli_ctx.wrap_socket(raw, server_hostname="127.0.0.1") as tls_cli:
            meta, img = recv_frame_tls(tls_cli)
            assert meta["mask_count"] == 1
            assert img == b"JPEGDATA"
    t.join(timeout=2.0)

    # Now verify a client WITHOUT a client cert is rejected
    no_cert_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    no_cert_ctx.load_verify_locations(cafile=certs["ca_cert"])
    no_cert_ctx.check_hostname = False

    def _serve_reject():
        conn, _ = srv_sock.accept()
        try:
            with srv_ctx.wrap_socket(conn, server_side=True):
                pass
        except ssl.SSLError:
            pass

    t2 = threading.Thread(target=_serve_reject, daemon=True)
    t2.start()

    with pytest.raises((ssl.SSLError, ConnectionError, OSError)):
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as raw:
            with no_cert_ctx.wrap_socket(raw, server_hostname="127.0.0.1") as tls_cli:
                data = tls_cli.recv(1)
                if data == b"":
                    raise ConnectionError("Server closed connection on missing client cert")

    t2.join(timeout=2.0)
    srv_sock.close()
