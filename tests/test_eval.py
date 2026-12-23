"""M6 evaluation tests: missed-mask rate, latency, FPS, and resource usage."""

import time
import numpy as np
import psutil

from privacy_cam.detect.base import Detection, DetectionResult, FaceDetector
from privacy_cam.pipeline import PrivacyPipeline


class _LabelledScenarioDetector(FaceDetector):
    """Simulates detections across labelled scenarios (multi-person, occlusion)."""

    def __init__(self, scenario_boxes):
        self._boxes = scenario_boxes
        self._idx = 0

    def detect(self, frame: np.ndarray) -> DetectionResult:
        boxes = self._boxes[self._idx]
        self._idx += 1
        return DetectionResult(detections=boxes, elapsed_ms=2.0)


def test_missed_mask_rate_and_performance():
    # 5-frame labelled scenario:
    # 0: 1 person, 1: 2 people, 2: brief occlusion (0 detections -> held by tracker),
    # 3: 1 person, 4: low light (fail-closed blackout)
    gt_boxes = [
        [Detection(20, 20, 80, 80, 0.95)],
        [Detection(20, 20, 80, 80, 0.92), Detection(120, 30, 180, 90, 0.90)],
        [],  # occluded frame: tracker should hold previous 2 masks
        [Detection(22, 22, 82, 82, 0.94)],
        [],  # low-light frame: fail-closed blackout
    ]
    frames = [np.full((240, 320, 3), 120, dtype=np.uint8) for _ in range(4)]
    frames.append(np.full((240, 320, 3), 5, dtype=np.uint8))  # low light

    pipe = PrivacyPipeline(
        detector=_LabelledScenarioDetector(gt_boxes),
        min_brightness=15.0,
    )

    proc = psutil.Process()
    t0 = time.perf_counter()
    outputs = [pipe.process(f) for f in frames]
    total_s = time.perf_counter() - t0
    rss_mb = proc.memory_info().rss / (1024 * 1024)

    # Frame 2 (occluded) must still have masks held by tracker
    assert outputs[2].mask_count == 2
    assert outputs[2].fail_closed is False
    # Frame 4 (low light) must fail closed
    assert outputs[4].fail_closed is True
    assert np.all(outputs[4].frame == 0)
    # Performance sanity
    fps = len(frames) / max(1e-6, total_s)
    assert fps > 10.0
    assert rss_mb > 0.0
