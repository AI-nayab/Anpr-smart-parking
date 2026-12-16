"""
modules/video_processor.py
--------------------------
Phase 2: plate detection on video files and live webcam streams.

Pipeline per processed frame:
    YOLO detect -> crop -> (fast) OCR -> VehicleTracker vote -> annotate

OCR is the slow step, so once a track has been read as a *valid* plate in a
few frames it is "settled" and later frames reuse that text without OCR.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Iterator, Optional, Union

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from modules.detector import PlateDetector
from modules.image_processor import crop_roi, draw_detections
from modules.ocr import PlateOCR
from modules.pipeline import recognise_roi
from modules.vehicle_tracker import TrackedVehicle, VehicleTracker

logger = logging.getLogger(__name__)

SETTLE_AFTER_FRAMES = 4   # reuse a valid read after this many frames


@dataclass
class VideoInfo:
    fps: float
    total_frames: int       # 0 / -1 for live sources
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.total_frames / self.fps if self.fps > 0 and self.total_frames > 0 else 0.0


def open_capture(source: Union[str, int]):
    """Open a video file path or webcam index. Raises RuntimeError on failure."""
    if cv2 is None:
        raise RuntimeError("opencv is not installed")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video source: {source!r}")
    return cap


def get_video_info(cap) -> VideoInfo:
    return VideoInfo(
        fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
        total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
    )


def iter_frames(
    cap, frame_skip: int = 3, max_frames: Optional[int] = None
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, frame) for every ``frame_skip``-th frame."""
    frame_skip = max(1, int(frame_skip))
    idx = 0
    yielded = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_skip == 0:
            yield idx, frame
            yielded += 1
            if max_frames and yielded >= max_frames:
                break
        idx += 1


def process_frame(
    frame: np.ndarray,
    frame_idx: int,
    detector: PlateDetector,
    ocr: PlateOCR,
    tracker: VehicleTracker,
    auto_correct: bool = True,
) -> tuple[np.ndarray, list[TrackedVehicle]]:
    """Process one frame; returns (annotated_frame, active_tracks)."""
    detections = detector.detect(frame)
    enriched: list[dict] = []

    for det in detections:
        roi = crop_roi(frame, det["box"], padding=6)
        item = dict(det, crop=roi)

        trk = tracker.match(det["box"])
        if trk and trk.is_valid and trk.frame_count >= SETTLE_AFTER_FRAMES:
            # settled: reuse the voted text, skip the expensive OCR
            item.update(plate_text=trk.plate_text, ocr_conf=trk.confidence, valid=True)
        else:
            try:
                res = recognise_roi(roi, ocr, auto_correct=auto_correct, fast=True)
                item.update(
                    plate_text=res["plate"],
                    ocr_conf=res["ocr_conf"],
                    valid=res["valid"],
                )
            except Exception as exc:  # one bad crop must not stop the video
                logger.warning("OCR failed on frame %s: %s", frame_idx, exc)
        enriched.append(item)

    tracks = tracker.update(enriched, frame_idx=frame_idx)

    boxes, labels, confs = [], [], []
    for t in tracks:
        if t.last_frame != frame_idx:
            continue
        boxes.append(t.box)
        labels.append(t.plate_text or "...")
        confs.append(t.yolo_conf)
    annotated = draw_detections(frame, boxes, labels, confs) if boxes else frame
    return annotated, tracks


def process_video(
    cap,
    detector: PlateDetector,
    ocr: PlateOCR,
    tracker: Optional[VehicleTracker] = None,
    frame_skip: int = 3,
    max_frames: Optional[int] = None,
    auto_correct: bool = True,
    on_frame: Optional[Callable[[int, np.ndarray, list[TrackedVehicle]], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> tuple[list[TrackedVehicle], int]:
    """
    Run the full pipeline over a capture.

    ``on_frame(idx, annotated, tracks)`` is called per processed frame (for
    progress / live preview).  ``should_stop()`` allows cancelling.
    Returns (confirmed_tracks, processed_frame_count).
    """
    tracker = tracker or VehicleTracker(max_age_frames=max(5, 45 // max(1, frame_skip)))
    tracker.reset()
    processed = 0
    for idx, frame in iter_frames(cap, frame_skip, max_frames):
        if should_stop and should_stop():
            break
        annotated, tracks = process_frame(
            frame, idx, detector, ocr, tracker, auto_correct
        )
        processed += 1
        if on_frame:
            on_frame(idx, annotated, tracks)
    return tracker.confirmed_vehicles(), processed
