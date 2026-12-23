"""Core privacy-preserving frame processing pipeline."""

from dataclasses import dataclass
from typing import Optional
import time
import cv2
import numpy as np

from privacy_cam.detect.base import FaceDetector
from privacy_cam.mask import MaskMode, apply_masks, blackout_frame
from privacy_cam.track import IoUTracker


@dataclass
class FrameOutput:
    """Masked frame and non-identifying metadata."""

    frame: np.ndarray
    mask_count: int
    fail_closed: bool
    fail_reason: Optional[str]
    latency_ms: float
    timestamp_ns: int


class PrivacyPipeline:
    """Runs detection, fail-closed checks, tracking, and masking in RAM."""

    def __init__(
        self,
        detector: FaceDetector,
        tracker: Optional[IoUTracker] = None,
        mask_mode: MaskMode = MaskMode.SOLID,
        safety_margin: float = 0.20,
        timeout_ms: float = 250.0,
        min_brightness: float = 15.0,
    ) -> None:
        self.detector = detector
        self.tracker = tracker or IoUTracker()
        self.mask_mode = mask_mode
        self.safety_margin = safety_margin
        self.timeout_ms = timeout_ms
        self.min_brightness = min_brightness

    def process(self, raw_frame: np.ndarray) -> FrameOutput:
        t0 = time.perf_counter()
        ts_ns = time.time_ns()

        # 1. Low-light check -> fail closed
        gray = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
        if float(np.mean(gray)) < self.min_brightness:
            return FrameOutput(
                frame=blackout_frame(raw_frame),
                mask_count=0,
                fail_closed=True,
                fail_reason="low_light",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                timestamp_ns=ts_ns,
            )

        # 2. Run detector
        det_res = self.detector.detect(raw_frame)

        # 3. Model error -> fail closed
        if det_res.error is not None:
            return FrameOutput(
                frame=blackout_frame(raw_frame),
                mask_count=0,
                fail_closed=True,
                fail_reason=f"model_error:{det_res.error}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                timestamp_ns=ts_ns,
            )

        # 4. Timeout -> fail closed
        if det_res.elapsed_ms > self.timeout_ms:
            return FrameOutput(
                frame=blackout_frame(raw_frame),
                mask_count=0,
                fail_closed=True,
                fail_reason="timeout",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                timestamp_ns=ts_ns,
            )

        # 5. Uncertain detection -> fail closed
        if det_res.uncertain:
            return FrameOutput(
                frame=blackout_frame(raw_frame),
                mask_count=0,
                fail_closed=True,
                fail_reason="uncertain_detection",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                timestamp_ns=ts_ns,
            )

        # 6. Track & hold masks briefly after lost detection
        active_boxes = self.tracker.update(det_res.detections)
        masked = apply_masks(
            raw_frame,
            active_boxes,
            mode=self.mask_mode,
            safety_margin=self.safety_margin,
        )

        return FrameOutput(
            frame=masked,
            mask_count=len(active_boxes),
            fail_closed=False,
            fail_reason=None,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            timestamp_ns=ts_ns,
        )
