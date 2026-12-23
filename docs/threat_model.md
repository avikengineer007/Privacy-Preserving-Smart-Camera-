# Threat Model

## Assets Protected
- Raw unmasked video frames containing identifiable faces/heads.
- System credentials (mTLS private keys, CA certificates).

## Threats & Mitigations
| Threat | Mitigation |
| --- | --- |
| Raw pixels written to disk, logs, or crash dumps | Capture, detection, tracking, and masking run in RAM inside an isolated child process (`IsolatedCaptureWorker`). Only masked JPEG bytes cross IPC. |
| Detector failure, timeout, low light, or uncertain box leaks unmasked face | Fail-closed gate (`PrivacyPipeline.process`) zeroes the entire frame (`blackout_frame`) on model error, timeout, low luma, or uncertain detection. |
| Brief occlusion or missed detection between frames | `IoUTracker` holds active masks for `max_age_frames` after a lost detection. |
| Eavesdropping or unauthorized stream viewer | `MTLSStreamServer` enforces TLS 1.2+ with `CERT_REQUIRED` mutual authentication; no hardcoded keys in source. |
| Remote unmasking or identity tracking | No face recognition, no identity database, and no remote unmask switch exist. |

## Plain Limitations
- **Non-facial identifiers:** Masking faces/heads does **not** prevent identification via **clothing, gait, body shape, or background** (e.g., room layout, badges, reflections).
- **Demo mask modes:** `blur` and `pixelate` are provided strictly for demonstration and are **weaker** than the default opaque `solid` fill.
