"""Capture interfaces for in-RAM frame acquisition."""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class FrameSource(ABC):
    """Abstract base class for camera/video frame sources.

    All frames are returned strictly in RAM as BGR numpy arrays.
    """

    @abstractmethod
    def read(self) -> Optional[np.ndarray]:
        """Read the next frame into RAM, or return None on EOF/error."""

    @abstractmethod
    def release(self) -> None:
        """Release underlying capture resources."""

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
