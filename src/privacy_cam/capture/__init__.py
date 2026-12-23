"""Capture backends."""

from .base import FrameSource
from .opencv_source import OpenCVFrameSource

__all__ = ["FrameSource", "OpenCVFrameSource"]
