"""Process-isolated capture and masking worker.

Raw frames are acquired, detected, tracked, masked, and JPEG-encoded
inside an isolated child process. Only masked JPEG bytes and
non-identifying metadata ever cross the IPC queue.
"""

from dataclasses import dataclass
import multiprocessing as mp
import os
import queue
from typing import Any, Callable, Dict, Optional
import cv2

from privacy_cam.capture.base import FrameSource
from privacy_cam.pipeline import PrivacyPipeline


@dataclass(frozen=True)
class MaskedPacket:
    """IPC payload containing only masked JPEG bytes and non-identifying metadata."""

    jpeg_bytes: bytes
    mask_count: int
    fail_closed: bool
    fail_reason: Optional[str]
    latency_ms: float
    timestamp_ns: int
    worker_pid: int


def _worker_loop(
    source_factory: Callable[[], FrameSource],
    pipeline_factory: Callable[[], PrivacyPipeline],
    out_queue: mp.Queue,
    stop_event: mp.Event,
    jpeg_quality: int,
) -> None:
    pid = os.getpid()
    source = source_factory()
    pipeline = pipeline_factory()
    try:
        while not stop_event.is_set():
            raw_frame = source.read()
            if raw_frame is None:
                break
            out = pipeline.process(raw_frame)
            ok, buf = cv2.imencode(
                ".jpg", out.frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
            )
            if not ok:
                continue
            pkt = MaskedPacket(
                jpeg_bytes=buf.tobytes(),
                mask_count=out.mask_count,
                fail_closed=out.fail_closed,
                fail_reason=out.fail_reason,
                latency_ms=out.latency_ms,
                timestamp_ns=out.timestamp_ns,
                worker_pid=pid,
            )
            try:
                out_queue.put(pkt, timeout=0.1)
            except queue.Full:
                pass
    finally:
        source.release()


class IsolatedCaptureWorker:
    """Manages the isolated capture+masking child process."""

    def __init__(
        self,
        source_factory: Callable[[], FrameSource],
        pipeline_factory: Callable[[], PrivacyPipeline],
        maxsize: int = 4,
        jpeg_quality: int = 85,
    ) -> None:
        self._ctx = mp.get_context("spawn")
        self._queue: mp.Queue = self._ctx.Queue(maxsize=maxsize)
        self._stop_event: mp.Event = self._ctx.Event()
        self._proc = self._ctx.Process(
            target=_worker_loop,
            args=(source_factory, pipeline_factory, self._queue, self._stop_event, jpeg_quality),
            daemon=True,
        )

    def start(self) -> None:
        self._proc.start()

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid

    def read_packet(self, timeout: float = 2.0) -> Optional[MaskedPacket]:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop_event.set()
        self._proc.join(timeout=3.0)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=1.0)
