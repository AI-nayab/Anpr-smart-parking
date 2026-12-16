"""
modules/vehicle_tracker.py
--------------------------
Lightweight plate tracker for video streams (Phase 2).

Detections are associated across frames by IoU (greedy, best pair first), so
no external tracking library is needed and it runs on CPU.

Why voting?  OCR on a single video frame is noisy: the same plate may be read
as "AP39AB1234" in one frame and "AP39A81234" in the next.  Each track keeps
a confidence-weighted vote per text, and valid Indian plates count double, so
the reported plate is the most consistently read one.

Ageing is measured in *frames* (not wall-clock seconds) so the tracker behaves
the same when a recorded video is processed faster than real time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

_VALID_BONUS = 2.0   # vote multiplier for texts that validate as plates


@dataclass
class TrackedVehicle:
    """One physical plate followed across frames."""

    track_id: int
    box: list[int]                       # latest [x1, y1, x2, y2]
    first_frame: int = 0
    last_frame: int = 0
    frame_count: int = 1
    min_hits: int = 3                    # frames needed to be "confirmed"
    yolo_conf: float = 0.0               # best YOLO confidence seen
    votes: dict[str, float] = field(default_factory=dict)
    best_text_conf: dict[str, float] = field(default_factory=dict)
    valid_texts: set[str] = field(default_factory=set)
    best_crop: Optional[np.ndarray] = None
    best_crop_score: float = -1.0

    # -- derived ---------------------------------------------------------
    @property
    def plate_text(self) -> str:
        """Most-voted text ('' if OCR never produced anything)."""
        if not self.votes:
            return ""
        return max(self.votes.items(), key=lambda kv: kv[1])[0]

    @property
    def confidence(self) -> float:
        """Best OCR confidence seen for the winning text."""
        return self.best_text_conf.get(self.plate_text, 0.0)

    @property
    def is_valid(self) -> bool:
        return self.plate_text in self.valid_texts

    @property
    def confirmed(self) -> bool:
        return self.frame_count >= self.min_hits and bool(self.plate_text)

    # -- mutation --------------------------------------------------------
    def update(
        self,
        frame_idx: int,
        box: list[int],
        plate_text: str = "",
        ocr_conf: float = 0.0,
        yolo_conf: float = 0.0,
        valid: bool = False,
        crop: Optional[np.ndarray] = None,
    ) -> None:
        self.box = box
        self.last_frame = frame_idx
        self.frame_count += 1
        self.yolo_conf = max(self.yolo_conf, yolo_conf)
        if plate_text:
            weight = ocr_conf * (_VALID_BONUS if valid else 1.0)
            self.votes[plate_text] = self.votes.get(plate_text, 0.0) + weight
            self.best_text_conf[plate_text] = max(
                self.best_text_conf.get(plate_text, 0.0), ocr_conf
            )
            if valid:
                self.valid_texts.add(plate_text)
        # keep the crop that gave the most confident read (for the report UI)
        score = ocr_conf if plate_text else yolo_conf * 0.1
        if crop is not None and score > self.best_crop_score:
            self.best_crop, self.best_crop_score = crop, score


def _iou(box_a: list[int], box_b: list[int]) -> float:
    """Intersection-over-Union of two [x1, y1, x2, y2] boxes."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (xa2 - xa1) * (ya2 - ya1) + (xb2 - xb1) * (yb2 - yb1) - inter
    return inter / union if union > 0 else 0.0


class VehicleTracker:
    """
    IoU-based multi-plate tracker.

    Parameters
    ----------
    iou_threshold:
        Minimum IoU to link a detection to an existing track.
    max_age_frames:
        A track unseen for more than this many frames is closed.
    min_hits:
        Frames a track must be seen in to count as confirmed.
    """

    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_age_frames: int = 15,
        min_hits: int = 3,
    ) -> None:
        self._iou_threshold = iou_threshold
        self._max_age = max_age_frames
        self._min_hits = min_hits
        self._tracks: dict[int, TrackedVehicle] = {}
        self._finished: list[TrackedVehicle] = []
        self._next_id = 1
        self._frame = 0

    # ------------------------------------------------------------------
    def update(
        self, detections: list[dict], frame_idx: Optional[int] = None
    ) -> list[TrackedVehicle]:
        """
        Feed one frame's detections.

        Each detection dict needs ``box``; it may also carry ``plate_text``,
        ``ocr_conf``, ``confidence`` (YOLO), ``valid`` and ``crop``.
        Returns the currently active tracks.
        """
        if frame_idx is None:
            frame_idx = self._frame + 1
        self._frame = frame_idx

        # 1. close stale tracks
        for tid in [t for t, trk in self._tracks.items()
                    if frame_idx - trk.last_frame > self._max_age]:
            self._finished.append(self._tracks.pop(tid))

        # 2. greedy association: best IoU pairs first
        pairs = []
        for di, det in enumerate(detections):
            for tid, trk in self._tracks.items():
                score = _iou(det["box"], trk.box)
                if score >= self._iou_threshold:
                    pairs.append((score, di, tid))
        pairs.sort(reverse=True)

        used_det: set[int] = set()
        used_trk: set[int] = set()
        for _score, di, tid in pairs:
            if di in used_det or tid in used_trk:
                continue
            self._apply(self._tracks[tid], frame_idx, detections[di])
            used_det.add(di)
            used_trk.add(tid)

        # 3. unmatched detections start new tracks
        for di, det in enumerate(detections):
            if di in used_det:
                continue
            trk = TrackedVehicle(
                track_id=self._next_id,
                box=det["box"],
                first_frame=frame_idx,
                last_frame=frame_idx,
                min_hits=self._min_hits,
            )
            self._next_id += 1
            self._apply(trk, frame_idx, det, first=True)
            self._tracks[trk.track_id] = trk

        return list(self._tracks.values())

    @staticmethod
    def _apply(trk: TrackedVehicle, frame_idx: int, det: dict, first: bool = False) -> None:
        if first:
            trk.frame_count = 0       # update() below counts this frame
        trk.update(
            frame_idx=frame_idx,
            box=det["box"],
            plate_text=det.get("plate_text", ""),
            ocr_conf=det.get("ocr_conf", 0.0),
            yolo_conf=det.get("confidence", 0.0),
            valid=det.get("valid", False),
            crop=det.get("crop"),
        )

    # ------------------------------------------------------------------
    def match(self, box: list[int]) -> Optional[TrackedVehicle]:
        """Active track that best overlaps *box* (None if below threshold)."""
        best, best_iou = None, self._iou_threshold
        for trk in self._tracks.values():
            score = _iou(box, trk.box)
            if score >= best_iou:
                best, best_iou = trk, score
        return best

    def active_tracks(self) -> list[TrackedVehicle]:
        return list(self._tracks.values())

    def all_tracks(self) -> list[TrackedVehicle]:
        """Finished + active tracks, in order of first appearance."""
        return sorted(
            self._finished + list(self._tracks.values()),
            key=lambda t: t.track_id,
        )

    def confirmed_vehicles(self) -> list[TrackedVehicle]:
        """Tracks seen in at least ``min_hits`` frames with a text read."""
        return [t for t in self.all_tracks() if t.confirmed]

    def reset(self) -> None:
        """Forget everything (call between videos)."""
        self._tracks.clear()
        self._finished.clear()
        self._next_id = 1
        self._frame = 0
