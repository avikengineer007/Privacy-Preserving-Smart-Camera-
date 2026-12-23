"""ONNX Runtime and OpenCV fallback face detectors."""

import os
import time
from typing import List, Optional
import cv2
import numpy as np
import onnxruntime as ort

from .base import Detection, DetectionResult, FaceDetector


class OnnxYuNetDetector(FaceDetector):
    """Face detector using OpenCV's YuNet ONNX model via ONNX Runtime.

    Falls back to OpenCV Haar cascade if the ONNX model file is not present
    and `allow_haar_fallback=True`.
    """

    def __init__(
        self,
        model_path: str = "models/face_detection_yunet_2023mar.onnx",
        confidence_threshold: float = 0.55,
        uncertain_threshold: float = 0.30,
        allow_haar_fallback: bool = True,
    ) -> None:
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.uncertain_threshold = uncertain_threshold
        self._session: Optional[ort.InferenceSession] = None
        self._haar: Optional[cv2.CascadeClassifier] = None

        if os.path.isfile(model_path):
            self._session = ort.InferenceSession(
                model_path, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
        elif allow_haar_fallback and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = os.path.join(
                cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
            )
            self._haar = cv2.CascadeClassifier(cascade_path)
        elif not allow_haar_fallback:
            raise FileNotFoundError(f"ONNX model not found: {model_path}")

    @property
    def backend_name(self) -> str:
        return "onnxruntime" if self._session is not None else "haar_fallback"

    def detect(self, frame: np.ndarray) -> DetectionResult:
        t0 = time.perf_counter()
        try:
            if frame is None or frame.size == 0:
                return DetectionResult(error="empty_frame", elapsed_ms=0.0)

            if self._session is not None:
                detections, uncertain = self._detect_onnx(frame)
            elif self._haar is not None:
                detections, uncertain = self._detect_haar(frame)
            else:
                return DetectionResult(error="no_detector_loaded", elapsed_ms=0.0)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return DetectionResult(
                detections=detections,
                uncertain=uncertain,
                elapsed_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return DetectionResult(error=str(exc), elapsed_ms=elapsed_ms)

    def _detect_onnx(self, frame: np.ndarray) -> tuple[List[Detection], bool]:
        h, w = frame.shape[:2]
        # YuNet expects NCHW float32 RGB/BGR resized to 320x320 or 640x640
        target_w, target_h = 320, 320
        resized = cv2.resize(frame, (target_w, target_h))
        blob = resized.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        outputs = self._session.run(None, {self._input_name: blob})

        detections: List[Detection] = []
        uncertain = False
        scale_x = w / float(target_w)
        scale_y = h / float(target_h)

        # Support standard YuNet / generic [N, >=5] output layouts
        preds = np.asarray(outputs[0])
        if preds.ndim == 3:
            preds = preds[0]
        for row in preds:
            if len(row) < 5:
                continue
            score = float(row[4])
            if score >= self.confidence_threshold:
                x1 = int(max(0, row[0] * scale_x))
                y1 = int(max(0, row[1] * scale_y))
                x2 = int(min(w, (row[0] + row[2]) * scale_x))
                y2 = int(min(h, (row[1] + row[3]) * scale_y))
                if x2 > x1 and y2 > y1:
                    detections.append(Detection(x1, y1, x2, y2, score=score, label="face"))
            elif score >= self.uncertain_threshold:
                uncertain = True

        return detections, uncertain

    def _detect_haar(self, frame: np.ndarray) -> tuple[List[Detection], bool]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self._haar.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        detections: List[Detection] = []
        for (x, y, w, h) in rects:
            detections.append(
                Detection(int(x), int(y), int(x + w), int(y + h), score=1.0, label="face")
            )
        return detections, False
