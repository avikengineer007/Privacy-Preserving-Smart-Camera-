"""Detection backends."""

from .base import Detection, DetectionResult, FaceDetector
from .onnx_detector import OnnxYuNetDetector

__all__ = ["Detection", "DetectionResult", "FaceDetector", "OnnxYuNetDetector"]
