# Privacy-Preserving Smart Camera with Edge/On-Sensor Identity Masking

A privacy-preserving smart camera pipeline where identities are masked in RAM inside an isolated capture process **before** any frame is stored, displayed remotely, or transmitted.

## Pipeline
`capture -> detect -> fail-closed gate -> track -> mask -> encode -> mTLS stream -> dashboard`

## Quickstart
```bash
pip install -e ".[dev,dashboard]"
pytest -v
```

## Key Features
- **Process Isolation:** Raw frames stay in RAM inside `IsolatedCaptureWorker`; only masked JPEG bytes and non-identifying metadata cross IPC.
- **Fail-Closed:** Model errors, timeouts, low light, and uncertain detections black out the entire frame.
- **Opaque Solid-Fill Default:** 20% safety margin around detections (`blur` and `pixelate` are demo-only and weaker).
- **mTLS Streaming:** Mutual-TLS authentication with no hardcoded keys.
- **Dashboard:** Live masked stream, FPS, latency, mask count, and system state.
- **Raspberry Pi 5 / IMX500 Ready:** `PiCamera2Source` and `IMX500EdgeSource` adapters in `src/privacy_cam/capture/picamera_source.py`.

## Plain Limitations
- Masking faces/heads does **not** prevent identification via **clothing, gait, body shape, or background**.
- Even with Sony IMX500 on-sensor detection, the Raspberry Pi host still receives the image and applies the mask in RAM (**edge masking**).
- No face recognition, identity database, or remote unmask switch is included.

## Documentation
- [Architecture & Trust Boundary](docs/architecture.md)
- [Threat Model](docs/threat_model.md)
- [Evaluation Report](docs/evaluation_report.md)
