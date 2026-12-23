"""Raspberry Pi 5 (picamera2) and Sony IMX500 capture adapters.

Honesty / Trust Boundary Note:
Even when using the Sony IMX500 for on-sensor neural network detection,
the Raspberry Pi host still receives the unmasked image from the sensor
and applies the pixel mask in RAM. Therefore, this is **edge masking**
(not true in-sensor pixel masking), and the trust boundary encompasses
the isolated capture+mask process on the Raspberry Pi.
"""

from typing import Optional, Tuple, List
import numpy as np

from .base import FrameSource
from privacy_cam.detect.base import Detection


class PiCamera2Source(FrameSource):
    """Capture frames into RAM on Raspberry Pi 5 using picamera2."""

    def __init__(self, width: int = 640, height: int = 480) -> None:
        try:
            from picamera2 import Picamera2  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "picamera2 is required on Raspberry Pi 5 (sudo apt install python3-picamera2)"
            ) from exc

        self._cam = Picamera2()
        cfg = self._cam.create_video_configuration(
            main={"size": (width, height), "format": "BGR888"}
        )
        self._cam.configure(cfg)
        self._cam.start()

    def read(self) -> Optional[np.ndarray]:
        return self._cam.capture_array("main")

    def release(self) -> None:
        self._cam.stop()
        self._cam.close()


class IMX500EdgeSource(PiCamera2Source):
    """Capture frames + on-sensor detections from Sony IMX500.

    Note: Detection runs on the IMX500 sensor, but pixel masking is still
    performed on the Raspberry Pi host in RAM (edge masking).
    """

    def read_with_sensor_detections(
        self,
    ) -> Tuple[Optional[np.ndarray], List[Detection]]:
        request = self._cam.capture_request()
        try:
            frame = request.make_array("main")
            metadata = request.get_metadata()
            # Placeholder for IMX500 tensor parsing; returns empty list if absent
            _ = metadata
            return frame, []
        finally:
            request.release()
