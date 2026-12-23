"""M1 tests: detection and masking in RAM."""

import numpy as np
from privacy_cam.detect import Detection, OnnxYuNetDetector
from privacy_cam.mask import MaskMode, apply_masks, blackout_frame, expand_box


def test_solid_mask_with_safety_margin():
    frame = np.full((200, 200, 3), 255, dtype=np.uint8)
    det = Detection(x1=50, y1=50, x2=100, y2=100, score=0.95)
    x1, y1, x2, y2 = expand_box(det, frame.shape, safety_margin=0.20)
    assert (x1, y1, x2, y2) == (40, 40, 110, 110)

    masked = apply_masks(frame, [det], mode=MaskMode.SOLID, safety_margin=0.20)
    # Inside expanded box is solid black (0, 0, 0)
    assert np.all(masked[40:110, 40:110] == 0)
    # Outside expanded box is untouched (255)
    assert np.all(masked[0:39, 0:39] == 255)


def test_demo_blur_and_pixelate_modes():
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 255, size=(120, 120, 3), dtype=np.uint8)
    det = Detection(x1=20, y1=20, x2=80, y2=80, score=0.9)

    blurred = apply_masks(frame, [det], mode=MaskMode.BLUR, safety_margin=0.1)
    pixelated = apply_masks(frame, [det], mode=MaskMode.PIXELATE, safety_margin=0.1)
    assert blurred.shape == frame.shape
    assert pixelated.shape == frame.shape
    assert not np.array_equal(blurred, frame)
    assert not np.array_equal(pixelated, frame)


def test_blackout_frame():
    frame = np.full((100, 100, 3), 180, dtype=np.uint8)
    out = blackout_frame(frame)
    assert out.shape == frame.shape
    assert np.all(out == 0)


def test_detector_runs_in_ram(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    detector = OnnxYuNetDetector(
        model_path=str(tmp_path / "missing.onnx"),
        allow_haar_fallback=True,
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    res = detector.detect(frame)
    # Either runs Haar fallback or fails closed with no_detector_loaded; never writes to disk
    assert res.error in (None, "no_detector_loaded")
    assert list(tmp_path.iterdir()) == []
