# Evaluation Report

## Automated Test Suite
All 12 unit and integration tests pass via `pytest -v`:
- **M1 (`tests/test_masking.py`):** Opaque solid-fill masking with 20% safety margin, demo-only blur/pixelate modes, fail-closed blackout, and in-RAM detector execution with zero disk writes.
- **M2 (`tests/test_tracking_failclosed.py`):** `IoUTracker` mask-hold hysteresis on lost detections, plus fail-closed blackout on low light, model error, timeout, and uncertain detection.
- **M3 (`tests/test_isolation_mtls.py`):** `IsolatedCaptureWorker` running in a separate OS PID, and `MTLSStreamServer`/`MTLSStreamClient` verifying mutual TLS authentication and rejecting unauthenticated clients.
- **M4 (`tests/test_dashboard.py`):** FastAPI dashboard `/` and `/api/status` endpoints.
- **M6 (`tests/test_eval.py`):** Multi-person, occlusion-hold, and low-light fail-closed scenario evaluation with FPS and RSS memory sanity checks.

## Notes on Real-World Evaluation
- For live webcam or consenting/public video evaluation, place an ONNX face detector at `models/face_detection_yunet_2023mar.onnx` and run `PrivacyPipeline` against labelled frames to measure missed-mask rate and run a separate face detector on the masked output to verify 0% re-detection.
