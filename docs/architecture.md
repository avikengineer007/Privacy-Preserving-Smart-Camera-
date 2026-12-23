# Architecture & Trust Boundary

## Pipeline

```mermaid
flowchart LR
    subgraph Isolated["Isolated Capture + Mask Process (RAM Only)"]
        CAP["Capture (Webcam / Video / PiCamera2 / IMX500)"]
        DET["Detect (ONNX Runtime / Haar Fallback)"]
        FC["Fail-Closed Gate (Error / Timeout / Low-Light / Uncertain)"]
        TRK["IoU Tracker + Mask-Hold Hysteresis"]
        MSK["Solid-Fill Mask (+20% Margin) / Blackout"]
        ENC["JPEG Encode"]
        CAP --> DET --> FC --> TRK --> MSK --> ENC
    end

    subgraph Transport["Encrypted Transport"]
        TLS["mTLS Stream (TLS 1.2+, Mutual Cert Auth)"]
    end

    subgraph Viewer["Viewer / Storage"]
        DASH["Dashboard (Masked Stream, FPS, Latency, State)"]
    end

    ENC -->|"Masked JPEG + Non-ID Metadata Only"| TLS --> DASH
```

## Trust Boundary (Honesty Rule)
- **Edge Masking:** Even when using the Sony IMX500 for on-sensor neural network detection, the Raspberry Pi host still receives the unmasked image from the sensor and applies the pixel mask in RAM.
- Unless pixels are masked *inside* the sensor silicon itself, this architecture is **edge masking**, and the trust boundary sits around the isolated capture+mask process.
