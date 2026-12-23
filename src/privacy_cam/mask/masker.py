"""Identity masking primitives.

Default mode is an opaque solid fill with a safety margin.
Blur and pixelation are provided strictly as demo-only options and are
explicitly weaker than opaque solid-fill masking.
"""

from enum import Enum
from typing import Iterable, Tuple
import cv2
import numpy as np

from privacy_cam.detect.base import Detection


class MaskMode(str, Enum):
    SOLID = "solid"        # Default, strongest: opaque solid fill
    BLUR = "blur"          # Demo-only, weaker
    PIXELATE = "pixelate"  # Demo-only, weaker


def expand_box(
    det: Detection,
    frame_shape: Tuple[int, int, int],
    safety_margin: float = 0.20,
) -> Tuple[int, int, int, int]:
    """Expand bounding box by `safety_margin` on each side, clamped to frame."""
    h, w = frame_shape[:2]
    bw = det.x2 - det.x1
    bh = det.y2 - det.y1
    mx = int(round(bw * safety_margin))
    my = int(round(bh * safety_margin))
    x1 = max(0, det.x1 - mx)
    y1 = max(0, det.y1 - my)
    x2 = min(w, det.x2 + mx)
    y2 = min(h, det.y2 + my)
    return x1, y1, x2, y2


def apply_masks(
    frame: np.ndarray,
    detections: Iterable[Detection],
    mode: MaskMode = MaskMode.SOLID,
    safety_margin: float = 0.20,
    solid_color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Return a copy of `frame` with all detected regions masked."""
    masked = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = expand_box(det, masked.shape, safety_margin=safety_margin)
        if x2 <= x1 or y2 <= y1:
            continue
        if mode == MaskMode.SOLID:
            masked[y1:y2, x1:x2] = solid_color
        elif mode == MaskMode.BLUR:
            # Demo-only (weaker than solid fill)
            roi = masked[y1:y2, x1:x2]
            k = max(15, ((min(x2 - x1, y2 - y1) // 3) | 1))
            masked[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
        elif mode == MaskMode.PIXELATE:
            # Demo-only (weaker than solid fill)
            roi = masked[y1:y2, x1:x2]
            rh, rw = roi.shape[:2]
            small = cv2.resize(roi, (max(2, rw // 12), max(2, rh // 12)), interpolation=cv2.INTER_LINEAR)
            masked[y1:y2, x1:x2] = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    return masked


def blackout_frame(frame: np.ndarray) -> np.ndarray:
    """Fail-closed blackout: zero out all pixels."""
    return np.zeros_like(frame)
