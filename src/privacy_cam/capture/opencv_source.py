"""OpenCV webcam and video file capture in RAM."""

from typing import Optional, Union
import cv2
import numpy as np

from .base import FrameSource


class OpenCVFrameSource(FrameSource):
    """Captures frames from a local webcam index or video file into RAM."""

    def __init__(self, source: Union[int, str] = 0, width: int = 640, height: int = 480) -> None:
        self._source = source
        self._cap = cv2.VideoCapture(source)
        if isinstance(source, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    @property
    def is_opened(self) -> bool:
        return bool(self._cap.isOpened())

    def read(self) -> Optional[np.ndarray]:
        if not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
