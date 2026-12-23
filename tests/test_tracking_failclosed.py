"""M2 tests: tracking hysteresis and fail-closed behavior."""

import numpy as np
from privacy_cam.detect.base import Detection, DetectionResult, FaceDetector
from privacy_cam.pipeline import PrivacyPipeline
from privacy_cam.track import IoUTracker


class StubDetector(FaceDetector):
    def __init__(self, result: DetectionResult):
        self._result = result

    def detect(self, frame: np.ndarray) -> DetectionResult:
        return self._result


def test_tracker_holds_mask_briefly_after_lost_detection():
    tracker = IoUTracker(max_age_frames=2, iou_threshold=0.3)
    det = Detection(10, 10, 50, 50, score=0.9)

    assert len(tracker.update([det])) == 1
    # Lost for 1 frame -> still held
    assert len(tracker.update([])) == 1
    # Lost for 2 frames -> still held
    assert len(tracker.update([])) == 1
    # Lost for 3 frames -> expired
    assert len(tracker.update([])) == 0


def test_fail_closed_low_light():
    dark_frame = np.full((100, 100, 3), 5, dtype=np.uint8)
    pipe = PrivacyPipeline(
        detector=StubDetector(DetectionResult(detections=[])),
        min_brightness=15.0,
    )
    out = pipe.process(dark_frame)
    assert out.fail_closed is True
    assert out.fail_reason == "low_light"
    assert np.all(out.frame == 0)


def test_fail_closed_model_error():
    bright_frame = np.full((100, 100, 3), 120, dtype=np.uint8)
    pipe = PrivacyPipeline(
        detector=StubDetector(DetectionResult(error="onnx_runtime_crash")),
    )
    out = pipe.process(bright_frame)
    assert out.fail_closed is True
    assert out.fail_reason.startswith("model_error:")
    assert np.all(out.frame == 0)


def test_fail_closed_timeout():
    bright_frame = np.full((100, 100, 3), 120, dtype=np.uint8)
    pipe = PrivacyPipeline(
        detector=StubDetector(DetectionResult(elapsed_ms=500.0)),
        timeout_ms=100.0,
    )
    out = pipe.process(bright_frame)
    assert out.fail_closed is True
    assert out.fail_reason == "timeout"
    assert np.all(out.frame == 0)


def test_fail_closed_uncertain_detection():
    bright_frame = np.full((100, 100, 3), 120, dtype=np.uint8)
    pipe = PrivacyPipeline(
        detector=StubDetector(DetectionResult(uncertain=True)),
    )
    out = pipe.process(bright_frame)
    assert out.fail_closed is True
    assert out.fail_reason == "uncertain_detection"
    assert np.all(out.frame == 0)
