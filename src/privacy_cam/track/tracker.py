"""Short-term IoU tracker with mask-hold hysteresis."""

from dataclasses import dataclass
from typing import Dict, List
from privacy_cam.detect.base import Detection


def _iou(a: Detection, b: Detection) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(1, (a.x2 - a.x1) * (a.y2 - a.y1))
    area_b = max(1, (b.x2 - b.x1) * (b.y2 - b.y1))
    return inter / float(area_a + area_b - inter)


@dataclass
class _Track:
    track_id: int
    box: Detection
    age_since_seen: int = 0


class IoUTracker:
    """Tracks detections across frames and holds masks briefly on lost detections."""

    def __init__(self, max_age_frames: int = 8, iou_threshold: float = 0.3) -> None:
        self.max_age_frames = max_age_frames
        self.iou_threshold = iou_threshold
        self._next_id = 1
        self._tracks: Dict[int, _Track] = {}

    def update(self, detections: List[Detection]) -> List[Detection]:
        """Match new detections to existing tracks and return all active boxes."""
        matched_tracks = set()
        matched_dets = set()

        for d_idx, det in enumerate(detections):
            best_tid = None
            best_iou = self.iou_threshold
            for tid, trk in self._tracks.items():
                if tid in matched_tracks:
                    continue
                score = _iou(trk.box, det)
                if score >= best_iou:
                    best_iou = score
                    best_tid = tid
            if best_tid is not None:
                self._tracks[best_tid].box = det
                self._tracks[best_tid].age_since_seen = 0
                matched_tracks.add(best_tid)
                matched_dets.add(d_idx)

        # Age unmatched tracks
        expired = []
        for tid, trk in self._tracks.items():
            if tid not in matched_tracks:
                trk.age_since_seen += 1
                if trk.age_since_seen > self.max_age_frames:
                    expired.append(tid)
        for tid in expired:
            del self._tracks[tid]

        # Create new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _Track(track_id=tid, box=det, age_since_seen=0)

        return [trk.box for trk in self._tracks.values()]
