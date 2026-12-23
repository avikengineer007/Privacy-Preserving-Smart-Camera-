"""Detection data structures and abstract detector interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass(frozen=True)
class Detection:
    """Axis-aligned bounding box in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    label: str = "face"


@dataclass
class DetectionResult:
    """Output of a single-frame detection pass."""

    detections: List[Detection] = field(default_factory=list)
    uncertain: bool = False
    error: Optional[str] = None
    elapsed_ms: float = 0.0


class FaceDetector(ABC):
    """Abstract base class for face/person detectors."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Run detection on a BGR frame in RAM."""
